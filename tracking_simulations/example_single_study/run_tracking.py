#%%

import os
import time
import argparse
import numpy as np
import xpart as xp
import xtrack as xt
import xcoll as xc
import xobjects as xo
import xsuite_utilities as xutil
import helpers
import xsuite_plot_functions as my_xpf
import pandas as pd
import helpers as hp
import matplotlib.pyplot as plt
import nafflib
import scipy.constants as const

config_file='config.yaml'


####### call/set config parameters #######
parameters = xutil.load_configuration_parameters (config_file)
xutil.correct_parameters_conflicts(parameters)

hp.tree_maker_tagging(parameters, tag="started")

ref_param = parameters['reference_parameters']
beambeam_param = parameters['beam_beam_parameters']
study_param = parameters['study_parameters']
# inject_param = parameters['injection_parameters']

study_type = study_param['study_type']

output_dir = study_param['output_dir']

os.makedirs(output_dir, exist_ok=True)

######################
####### xsuite #######
######################

## Load line from json
line = xt.Line.from_json(ref_param['line_name'])
line.config.XTRACK_USE_EXACT_DRIFTS = True

## Choose a context
context = xo.ContextCpu()         # For CPU
context_tracking = xo.ContextCpu(omp_num_threads='auto') # For CPU with activate multi-core CPU parallelization


## Transfer lattice on context and compile tracking code
line.build_tracker(_context=context)


# Cycle the line now to have the correct initialitation of the beam 
line.cycle(name_first_element=study_param['start_element'], inplace=True)


## Input lattice, table and survey
tt = line.get_table(attr=True)

## Ground motion
## ground motion
# ── Ground motion setup ───────────────────────────────────────────────────────
gm_param = parameters.get('ground_motion', {})
gm_flag  = gm_param.get('flag', False)

if gm_flag:
    keep_types    = set(gm_param['element_types'])
    bpm_names     = set(tt.rows['bpm.*'].name)
    corr_names    = set(tt.rows['hcor.*'].name) | set(tt.rows['vcor.*'].name)
    exclude_names = bpm_names | corr_names

    movable_mask     = np.array([et in keep_types and name not in exclude_names
                                 for et, name in zip(tt.element_type, tt.name)])
    movable_elements = tt.rows[movable_mask].name
    s_positions      = tt.rows[movable_mask].s

    gm_type      = gm_param['type']
    gm_frequency = float(gm_param['frequency'])
    gm_amplitude = float(gm_param['amplitude'])
    gm_seed      = int(gm_param.get('seed', 42))
    gm_update_n  = int(gm_param.get('update_every_n_turns', 1))
    n_turns      = study_param['number_of_turns']
    #frev         = float(ref_param['frev'])
    frev = float(ref_param['beta_relativistic']) * const.c / float(ref_param['circumference'])


    t_array      = np.arange(n_turns) / frev

    if gm_type == 'correlated':
	    gm_velocity = float(gm_param['velocity'])
	    
	    if gm_velocity == 0:
	        # v=0 → uncorrelated spatial displacement
	        print("velocity=0 → switching to uncorrelated spatial displacement")
	        np.random.seed(gm_seed)
	        omega      = 2 * np.pi * gm_frequency
	        rand_amp   = gm_amplitude * np.random.rand(len(movable_elements))
	        rand_phase = 2 * np.pi   * np.random.rand(len(movable_elements))
	        y_displacements = np.zeros((len(movable_elements), n_turns))
	        for i in range(len(movable_elements)):
	            y_displacements[i, :] = rand_amp[i] * np.cos(omega * t_array + rand_phase[i])
	    else:
	        wavelength  = gm_velocity / gm_frequency
	        k     = 2 * np.pi / wavelength
	        omega = 2 * np.pi * gm_frequency
	        s_grid, t_grid = np.meshgrid(s_positions, t_array, indexing='ij')
	        y_displacements = gm_amplitude * np.cos(k * s_grid - omega * t_grid)
	        print(f"Wavelength: {wavelength:.1f} m")
	
    elif gm_type == 'uncorrelated':
	    np.random.seed(gm_seed)
	    omega      = 2 * np.pi * gm_frequency
	    rand_amp   = gm_amplitude * np.random.rand(len(movable_elements))
	    rand_phase = 2 * np.pi   * np.random.rand(len(movable_elements))
	    y_displacements = np.zeros((len(movable_elements), n_turns))
	    for i in range(len(movable_elements)):
	        y_displacements[i, :] = rand_amp[i] * np.cos(omega * t_array + rand_phase[i])
	
    print(f"Ground motion: {gm_type}, f={gm_frequency} Hz, "
	      f"A={gm_amplitude*1e9:.1f} nm, {len(movable_elements)} elements")
    print(f"Displacement array: {y_displacements.shape}, update every {gm_update_n} turns")




# turn off beam-beam 
if beambeam_param['collisions']: 
    bb_elem_name = tt.rows[tt.element_type=='BeamBeamBiGaussian3D'].name
    for jj in bb_elem_name:
        line[jj].scale_strength = 0
        #line.get(jj).iscollective = True


## Enable synchrotron radiation 
# we choose the `mean` mode in which the mean power loss is applied without
# stochastic fluctuations (quantum excitation).
line.configure_radiation(model='mean')


## Opent injection bump
# line.vars['injection_bump.knob'] = 1 


## Full twiss 
tw = line.twiss(eneloss_and_damping=True)

if study_param['distribution']['type'] == 'grid_DA':
    max_x_sigma = study_param["distribution"]["max_x_sigma"]
    max_y_sigma = study_param["distribution"]["max_y_sigma"]
    points_x = study_param["distribution"]["points_x"]
    points_y = study_param["distribution"]["points_y"]
    particles, grid_details = xutil.generate_particle_grid (line, study_param, cartesian_polar='cartesian',
                                                            max_theta_x=max_x_sigma, min_theta_x=-max_x_sigma,
                                                            max_r_y=max_y_sigma, num_r_y_points=points_y,
                                                            num_theta_x_points=points_x)
    
elif study_param["distribution"]["type"] == "grid_MA":
    max_y_sigma = study_param["distribution"]["max_y_sigma"]
    points_y = study_param["distribution"]["points_y"]
    points_z = study_param["distribution"]["points_z"]

    delta_init_values = np.linspace(-0.02, 0.02, points_z) 

    particles, grid_details = xutil.generate_particle_grid (line, study_param, cartesian_polar='polar',                                                            
                                                            max_r_y=max_y_sigma, num_r_y_points=points_y, 
                                                            delta_initial_values=delta_init_values)
    
elif study_param["distribution"]["type"] == "gaussian_distribution_jobs":
    particles = xp.Particles.from_pandas(pd.read_hdf(study_param["distribution"]["particles_file"]))

elif study_param['distribution']['type'] in ('rectangular_jobs', 'polar_jobs'):
    myparticles = pd.read_parquet(study_param["distribution"]["particles_file"])
    x_normalized, y_normalized = myparticles["x_normalized"].values, myparticles["y_normalized"].values

    particles = line.build_particles(
        x_norm=x_normalized, px_norm=0,
        y_norm=y_normalized, py_norm=0,
        nemitt_x=ref_param['normalized_emittance_x'], nemitt_y=ref_param['normalized_emittance_y'],
        delta=study_param['delta_init'], _context=context) 
    
elif study_param['distribution']['type'] == 'distribution_matched':
    particles = xutil.generate_particle_distribution(line, study_param)

elif study_param['distribution']['type'] == 'fixed_distribution':
    particles = xp.Particles.from_pandas(pd.read_hdf(study_param["distribution"]["hdf_file"]))

else:
    raise ValueError('Unknown particle configuration')

## Tracking studies
if parameters['SR']['model'] == 'quantum':
    line.configure_radiation(model='quantum')

# turn on/off beam-beam and track
if beambeam_param['collisions']: 
   # wig_v = line.vv['on_wiggler_v']
   # line.vars['on_wiggler_v']=0

    if parameters['SR']['model'] == 'mean':
        line.configure_radiation(model='mean', model_beamstrahlung=None) #, model_bhabha="quantum" )
    else:
        if parameters['beam_beam_parameters']['beamstrahlung_on']:
            line.configure_radiation(model='quantum', model_beamstrahlung='quantum')
        else:
            line.configure_radiation(model='quantum', model_beamstrahlung=None)

    for jj in bb_elem_name:
        line[jj].scale_strength = 1.0
        #line.get(jj).iscollective = True
    
if study_type == 'FMA':
    line.configure_radiation(model=None, model_beamstrahlung=None)
    print('We have FMA so turning radiation off...')

## Dynamic injection bump for 1 turn
# xutil.activate_dynamic_injection_bump(line, inject_param, tw, peak_turn=0)
# line.enable_time_dependent_vars = True

if parameters['exciter']['enable']:
    print('Exciter enabled...')
    hp.insert_exciter_elements(line, parameters)

## Change context for multy CPU for tracking
line.discard_tracker()
line.build_tracker(_context=context_tracking)

# removes all markers
##line.optimize_for_tracking()

start_time = time.time()
start = time.time()

def track_with_ground_motion(line, particles, num_turns,
                              turn_by_turn_monitor=False,
                              with_progress=10,
                              freeze_longitudinal=False,
                              compute_orbit=False,
                              arc_bpm_names_for_orbit=None,
                              orbit_every_n=1):
    """
    Drop-in replacement for line.track() with ground motion and orbit measurement.
    Orbit is computed via twiss every orbit_every_n turns at arc BPM locations.
    Returns: (monitor, orbit_x_rms_vs_turns, orbit_y_rms_vs_turns)
    """

    if not gm_flag:
        line.track(particles, num_turns=num_turns,
                   turn_by_turn_monitor=turn_by_turn_monitor,
                   freeze_longitudinal=freeze_longitudinal,
                   with_progress=with_progress,
                   time=True)
        return line.record_last_track, None, None

    # ── Setup turn-by-turn monitor ────────────────────────────────────────────
    if turn_by_turn_monitor:
        monitor = xt.ParticlesMonitor(
            start_at_turn=0,
            stop_at_turn=num_turns,
            num_particles=particles._capacity)
    else:
        monitor = None

    # ── Setup orbit storage ───────────────────────────────────────────────────
    if compute_orbit and arc_bpm_names_for_orbit is not None:
        # Install monitors at arc BPMs
        bpm_monitors = {}
        for bpm_name in arc_bpm_names_for_orbit:
            mon_name = f'orb_monitor_{bpm_name}'
            if mon_name not in line.element_names:
                mon = xt.ParticlesMonitor(
                    start_at_turn=0,
                    stop_at_turn=num_turns,
                    num_particles=particles._capacity)
                line.insert_element(
                    element=mon,
                    name=mon_name,
                    at_s=float(tt.rows[bpm_name].s[0]))
                bpm_monitors[bpm_name] = mon_name

        # Rebuild tracker after inserting monitors
        line.discard_tracker()
        line.build_tracker()
        print(f"Installed {len(bpm_monitors)} BPM monitors")

        orbit_x_rms_vs_turns = np.full(num_turns, np.nan)
        orbit_y_rms_vs_turns = np.full(num_turns, np.nan)
    else:
        bpm_monitors = {}
        orbit_x_rms_vs_turns = None
        orbit_y_rms_vs_turns = None


    # ── Turn by turn loop ─────────────────────────────────────────────────────
    

    for turn in range(num_turns):

        if turn % max(with_progress, 1) == 0:
            alive   = np.sum(particles.state > 0)
            elapsed = time.time() - start_time
            eta     = elapsed / max(turn, 1) * (num_turns - turn)
            print(f"Turn {turn:6d}/{num_turns} | alive: {alive:6d} | "
                  f"elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s")

        # ── Update displacement ───────────────────────────────────────────────
        if turn % gm_update_n == 0:
            for name, dy in zip(movable_elements, y_displacements[:, turn]):
                #line.element_refs[name].shift_y = dy
                line[name].shift_y = dy

        # ── Track 1 turn ──────────────────────────────────────────────────────
        if monitor is not None:
            line.track(particles, num_turns=1,
                       turn_by_turn_monitor=monitor,
                       freeze_longitudinal=freeze_longitudinal)
        else:
            line.track(particles, num_turns=1,
                       freeze_longitudinal=freeze_longitudinal)



        # ── Compute orbit from BPM monitors ───────────────────────────────────────────
        if compute_orbit and bpm_monitors and turn % orbit_every_n == 0:
            y_centroids = []
            x_centroids = []
            for bpm_name, mon_name in bpm_monitors.items():
                mon = line[mon_name]
                # Extract as numpy arrays first
                state_np = np.array(mon.state[:, turn])
                y_np     = np.array(mon.y[:, turn])
                x_np     = np.array(mon.x[:, turn])
                alive    = state_np > 0
                if np.sum(alive) > 0:
                    y_centroids.append(np.mean(y_np[alive]))
                    x_centroids.append(np.mean(x_np[alive]))
            if len(y_centroids) > 0:
                orbit_y_rms_vs_turns[turn] = np.std(y_centroids) * 1e6  # um
                orbit_x_rms_vs_turns[turn] = np.std(x_centroids) * 1e6  # um


        if np.sum(particles.state > 0) == 0:
            print(f"All particles lost at turn {turn}")
            break

    # ── Reset displacements ───────────────────────────────────────────────────
    for name in movable_elements:
        #line.element_refs[name].shift_y = 0
        line[name].shift_y = 0

    # ── Print orbit summary ───────────────────────────────────────────────────
    if orbit_y_rms_vs_turns is not None:
        print(f"Mean orbit RMS x: {np.nanmean(orbit_x_rms_vs_turns):.4f} um")
        print(f"Mean orbit RMS y: {np.nanmean(orbit_y_rms_vs_turns):.4f} um")

    elapsed_total = time.time() - start_time
    print(f"Tracking done in {elapsed_total:.1f}s ({elapsed_total/60:.1f} min)")

    return monitor, orbit_x_rms_vs_turns, orbit_y_rms_vs_turns

#start = time.time()

######################

######################
########  DA  ########
######################

if study_type == 'DA':

    #line.track(particles, num_turns=study_param['number_of_turns'], turn_by_turn_monitor=True, time=True, with_progress=10)
    monitor = track_with_ground_motion(line, particles,
                             num_turns=study_param['number_of_turns'],
                             turn_by_turn_monitor=True,
                             with_progress=10)

    print(f'Tracked in {line.time_last_track} seconds')

    if 'jobs' in study_param['distribution']['type']:
        particles.sort(interleave_lost_particles=True)

        myturn = np.copy(context.nparray_from_context_array(particles.at_turn))
        particle_id = np.copy(context.nparray_from_context_array(particles.particle_id))
        mystate = np.copy(context.nparray_from_context_array(particles.state))

        res_array = np.column_stack([particle_id, myturn, mystate])

        res = pd.DataFrame(res_array, columns=['particle_id', 'turn', 'state'])

        csv_path = os.path.join(study_param['output_dir'], "res.csv")
        res.to_csv(csv_path, index=False)

    else:
        count = np.sum(particles.state > 0)

        if not count <= 0:
            particles.sort(interleave_lost_particles=True)

            my_xpf.DA_vs_turns(particles, grid_details['num_r_y_points'], grid_details['num_theta_x_points'], grid_details['x_normalized'], grid_details['y_normalized'], grid_details['delta_init'], output_dir=output_dir, plot_name='DA')
    
        else:
            print("All particles are dead...")


######################

######################
#####  intensity  ####
######################

elif study_type == 'intensity':

    array = []

    for turn in range(study_param["number_of_turns"]):

        if turn%100 == 0: 
            print(turn)

        #line.track(particles, num_turns=1)
        monitor = track_with_ground_motion(line, particles,
                             num_turns)

        count = np.sum(particles.state > 0)

        if count <= 0:
            print(f'All particles died {turn+1}')
            break

        array.append({"turn": turn + 1, "survived": count})

    df = pd.DataFrame(array)

    csv_path = os.path.join(output_dir, "result.csv")
    df.to_csv(csv_path, index=False)


######################

######################
#######  emit  #######
######################


elif study_type == 'emit':

    if 'jobs' in study_param['distribution']['type']:
        print('Not tested, probably need to copy the previous version but needs close inspection')

    else:
        #line.track(particles, num_turns=study_param['number_of_turns'], turn_by_turn_monitor=True, with_progress=10)
        monitor = track_with_ground_motion(line, particles,
                             num_turns=study_param['number_of_turns'],
                             turn_by_turn_monitor=True,
                             with_progress=10)
        particles.sort(interleave_lost_particles=True)

        dic_particles_all = xutil.tracking_data_process (tracking_data=line.record_last_track, 
                                    monitor_twiss=tw.rows[0], 
                                    norm_emit_x=ref_param['normalized_emittance_x'],
                                    norm_emit_y=ref_param['normalized_emittance_y'],
                                    sigma_z=ref_param['bunch_length'], sigma_delta=ref_param['energy_spread'],
                                    particle_id_to_use='all')

        keys_to_keep = [
            'x', 'y', 'zeta', 'delta',
            'state', 'at_turn', 'particle_id_list',
            'emit_x', 'emit_y', 'emit_zeta'
        ]

        filtered = {k: dic_particles_all[k] 
                    for k in keys_to_keep 
                    if k in dic_particles_all}
        
        # xutil.save_dict_to_h5(f'{output_dir}/dic_particles_all.h5', filtered)

        emit_y_last = dic_particles_all['emit_y'][-200:].mean()
        emit_x_last = dic_particles_all['emit_x'][-200:].mean()

        # Number of active particles at every recorded turn. In Xsuite,
        # positive state values identify active particles.
        state_history = np.asarray(filtered['state'])
        if state_history.ndim != 2:
            raise ValueError(
                f"Expected state with shape (particles, turns), "
                f"got {state_history.shape}"
            )

        n_survived = np.sum(state_history > 0, axis=0).astype(int)
        n_particles_initial = int(n_survived[0])
        survival_fraction = (
            n_survived / n_particles_initial
            if n_particles_initial > 0
            else np.full(n_survived.shape, np.nan)
        )

        n_survived_final = int(np.sum(np.asarray(particles.state) > 0))
        survival_fraction_final = (
            n_survived_final / n_particles_initial
            if n_particles_initial > 0
            else np.nan
        )
        
        ## Save last turns emittance to use for reference for ripple
        df = pd.DataFrame({
            'emit_x_last': [emit_x_last],
            'emit_y_last': [emit_y_last],
            'n_survived_final': [n_survived_final],
            'survival_fraction_final': [survival_fraction_final],
        })

        csv_path = os.path.join(output_dir, "emit_last_result.csv")
        df.to_csv(csv_path, index=False)

        ## Save all emittances per turn
        n_recorded_turns = len(filtered['emit_x'])
        if len(n_survived) != n_recorded_turns:
            raise ValueError(
                f"State history has {len(n_survived)} turns but emittance "
                f"history has {n_recorded_turns} turns"
            )

        df = pd.DataFrame({
            'turn': np.arange(n_recorded_turns),
            'emit_x': filtered['emit_x'],
            'emit_y_last': filtered['emit_y'],
            'n_survived': n_survived,
            'survival_fraction': survival_fraction,
        })

        csv_path = os.path.join(output_dir, "emit_data.csv")
        df.to_csv(csv_path, index=False)

        ## Save final distribution
        # df_particles = particles.to_pandas()

        # file_path = os.path.join(output_dir, "final_particle_distribution.hdf")
        # df_particles.to_hdf(file_path, key='df', mode='w')

        fig, axs = my_xpf.emittances_vs_turns(filtered['emit_x'], filtered['emit_y'], filtered['emit_zeta'], ref_param["emittance_x"], ref_param["emittance_y"])

        fig.savefig(f"{output_dir}/emit.png", dpi=300)


######################

######################
###  scan_emit_int  ##
######################

elif study_type == 'scan_emit_int':

    #line.track(particles, num_turns=study_param['number_of_turns'], turn_by_turn_monitor=True, with_progress=10)
    monitor = track_with_ground_motion(line, particles,
                             num_turns=study_param['number_of_turns'],
                             turn_by_turn_monitor=True,
                             with_progress=10)
    particles.sort(interleave_lost_particles=True)

    dic_particles_all = xutil.tracking_data_process (tracking_data=line.record_last_track, 
                                    monitor_twiss=tw.rows[0], 
                                    norm_emit_x=ref_param['normalized_emittance_x'],
                                    norm_emit_y=ref_param['normalized_emittance_y'],
                                    sigma_z=ref_param['bunch_length'], sigma_delta=ref_param['energy_spread'],
                                    particle_id_to_use='all')
    
    intensity = np.sum(particles.state > 0)

    emit_y_last = dic_particles_all['emit_y'][-200:].mean()
    emit_x_last = dic_particles_all['emit_x'][-200:].mean()
    
    df = pd.DataFrame({'intensity': [intensity], 'emit_x_last': [emit_x_last], 'emit_y_last': [emit_y_last]})

    csv_path = os.path.join(output_dir, "result.csv")
    df.to_csv(csv_path, index=False)

######################

######################
###  scan_DA_min  ###
######################

elif study_type == 'scan_DA_min':

    #line.track(particles, num_turns=study_param['number_of_turns'], turn_by_turn_monitor=True, with_progress=10)
    monitor = track_with_ground_motion(line, particles,
                             num_turns=study_param['number_of_turns'],
                             turn_by_turn_monitor=True,
                             with_progress=10)
    particles.sort(interleave_lost_particles=True)

    returns = my_xpf.DA_vs_turns(particles, grid_details['num_r_y_points'], grid_details['num_theta_x_points'], grid_details['x_normalized'], grid_details['y_normalized'], grid_details['delta_init'])

    DA_min = returns[2]
    
    df = pd.DataFrame({'DA_min': [DA_min]})

    csv_path = os.path.join(output_dir, "result.csv")
    df.to_csv(csv_path, index=False)


######################

######################
#######  FMA  ########
######################

elif study_type == 'FMA':

    # # # Turning off octupoles
    # for name in tw.rows['oc.*'].name:
    #     line[name].knl = 0

    # for name in tw.rows['dec.*'].name:
    #     line[name].knl = 0

    res = []

    #line.track(particles, num_turns=study_param['number_of_turns'], turn_by_turn_monitor=True, freeze_longitudinal=True)
    monitor = track_with_ground_motion(line, particles,
                             num_turns=study_param['number_of_turns'],
                             turn_by_turn_monitor=True,
                             with_progress=10,
                             freeze_longitudinal=True)

    particles.sort(interleave_lost_particles=True)

    x_matrix = line.record_last_track.x
    px_matrix = line.record_last_track.px
    y_matrix = line.record_last_track.y
    py_matrix = line.record_last_track.py
    particle_ids = line.record_last_track.particle_id
    particle_ids = particle_ids[:,0]

    start_window = 2000
    end_window = study_param['number_of_turns'] - start_window

    df_startx = xutil.nafflib_tune_calculation(
    q_coordinates=x_matrix[:, 0:start_window],
    pq_coordinates=px_matrix[:, 0:start_window],
    particle_id_list=particle_ids,
    number_harmonics=1,
    window_order=1,
    remove_nan_from_data='yes'
    )

    df_endx = xutil.nafflib_tune_calculation(
        q_coordinates=x_matrix[:, end_window:study_param['number_of_turns']],
        pq_coordinates=px_matrix[:, end_window:study_param['number_of_turns']],
        particle_id_list=particle_ids,
        number_harmonics=1,
        window_order=1,
        remove_nan_from_data='yes'
    )

    df_starty = xutil.nafflib_tune_calculation(
        q_coordinates=y_matrix[:, 0:start_window],
        pq_coordinates=py_matrix[:, 0:start_window],
        particle_id_list=particle_ids,
        number_harmonics=1,
        window_order=1,
        remove_nan_from_data='yes'
    )

    df_endy = xutil.nafflib_tune_calculation(
        q_coordinates=y_matrix[:, end_window:study_param['number_of_turns']],
        pq_coordinates=py_matrix[:, end_window:study_param['number_of_turns']],
        particle_id_list=particle_ids,
        number_harmonics=1,
        window_order=1,
        remove_nan_from_data='yes'
    )

    Qx_in = df_startx['Q1'].to_numpy()
    Qx_fi = df_endx['Q1'].to_numpy()
    Qy_in = df_starty['Q1'].to_numpy()
    Qy_fi = df_endy['Q1'].to_numpy()

    tune_diff = np.log10(np.sqrt((Qx_fi-Qx_in)**2 + (Qy_fi-Qy_in)**2))

    df = pd.DataFrame({
        "Qx_in": Qx_in,
        "Qx_fi": Qx_fi,
        "Qy_in": Qy_in,
        "Qy_fi": Qy_fi,
        "tune_diff": tune_diff,
        "particle_id": particles.particle_id,
        "state": particles.state
    })

    df.to_parquet(f"{output_dir}/res.parquet", index=False)

    # If our particles originate from a file we can easily copy the normalized
    # coordinates to easily plot them together with tunespace
    if study_param['distribution']['type'] in ('rectangular_jobs', 'polar_jobs'):
        
        init = []

        init = pd.DataFrame({
            "x": x_normalized,
            "y": y_normalized,
            "particle_id": particles.particle_id,
            "state": particles.state
            })

        init.to_parquet(f"{output_dir}/init.parquet", index=False)


######################

######################

######################
#####     MA     #####
######################

elif study_type == 'MA':

    #line.track(particles, num_turns=study_param['number_of_turns'], time=True, with_progress=5)
    monitor = track_with_ground_motion(line, particles,
                             num_turns=study_param['number_of_turns'],
                             turn_by_turn_monitor=True,
                             with_progress=5)

    print(f'Tracked in {line.time_last_track} seconds')

    if 'jobs' in study_param['distribution']['type']:
        myturn = np.copy(context.nparray_from_context_array(particles.at_turn))
        particle_id = np.copy(context.nparray_from_context_array(particles.particle_id))
        mystate = np.copy(context.nparray_from_context_array(particles.state))

        res_array = np.column_stack([particle_id, myturn, mystate])

        res = pd.DataFrame(res_array, columns=['particle_id', 'turn', 'state'])

        csv_path = os.path.join(output_folder, "res.csv")
        res.to_csv(csv_path, index=False)

    else:
        count = np.sum(particles.state > 0)

        if not count <= 0:
            particles.sort(interleave_lost_particles=True)

            my_xpf.MA_vs_turns(particles, grid_details['num_r_y_points'], grid_details['num_delta'], grid_details['x_normalized'], grid_details['y_normalized'], grid_details['delta_init'], output_dir=output_dir, plot_name='MA')
        
        else:
            print("All particles are dead...")

######################

else:
    print('Unknown study type...')

end = time.time()
print(f"Time elapsed: {end - start}")

hp.tree_maker_tagging(parameters, tag="completed")

print('Done!')


# %%
