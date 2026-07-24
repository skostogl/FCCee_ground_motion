import numpy as np
import xtrack as xt
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
# Orbit correction classes (same as LHC version, machine-independent)
# ══════════════════════════════════════════════════════════════════════════════

def _compute_correction(x_iter, response_matrix, n_micado=None, rcond=None,
                        n_singular_values=None, gain=1):

    if isinstance(response_matrix, (list, tuple)):
        assert len(response_matrix) == 3  # U, S, Vt
        U, S, Vh = response_matrix
        if n_singular_values is not None:
            U = U[:, :n_singular_values]
            S = S[:n_singular_values]
            Vh = Vh[:n_singular_values, :]
        # The SVD factors are used directly below. Reconstructing the full
        # BPM-by-corrector matrix here is unnecessary and very expensive.
        n_hcorrectors = Vh.shape[1]
    else:
        assert n_singular_values is None
        U = None
        S = None
        Vh = None
        n_hcorrectors = response_matrix.shape[1]

    if n_micado is not None:
        used_correctors = []
        for i_micado in range(n_micado):
            residuals = []
            for i_corr in range(n_hcorrectors):
                if i_corr in used_correctors:
                    residuals.append(np.nan)
                    continue
                mask_corr = np.zeros(n_hcorrectors, dtype=bool)
                mask_corr[i_corr] = True
                for i_used in used_correctors:
                    mask_corr[i_used] = True
                _, residual_x, rank_x, sval_x = np.linalg.lstsq(
                    response_matrix[:, mask_corr], -x_iter, rcond=rcond)
                residuals.append(residual_x[0])
            used_correctors.append(np.nanargmin(residuals))
        mask_corr = np.zeros(n_hcorrectors, dtype=bool)
        mask_corr[used_correctors] = True
    else:
        mask_corr = np.ones(n_hcorrectors, dtype=bool)
        mask_corr[:] = True

    if mask_corr.all() and S is not None:
        S_inv = np.zeros_like(S)
        S_inv[S > 0] = 1 / S[S > 0]
        if rcond is not None:
            S_inv[S < rcond * S[0]] = 0
        correction_masked = Vh.T.conj() @ (np.diag(S_inv) @ (U.T.conj() @ (-x_iter)))
    else:
        correction_masked, residual_x, rank_x, sval_x = np.linalg.lstsq(
            response_matrix[:, mask_corr], -x_iter, rcond=rcond)
    correction_masked *= gain

    correction_x = np.zeros(n_hcorrectors)
    correction_x[mask_corr] = correction_masked
    return correction_x


def _build_response_matrix(tw, monitor_names, corrector_names,
                           mode='closed', plane=None):
    assert mode in ['closed', 'open']
    assert plane in ['x', 'y']

    indices_monitors   = tw.rows.indices[monitor_names]
    indices_correctors = tw.rows.indices[corrector_names]
    bet_monitors    = tw['bet' + plane][indices_monitors]
    bet_correctors  = tw['bet' + plane][indices_correctors]
    mu_monitor      = tw['mu' + plane][indices_monitors]
    mux_correctors  = tw['mu' + plane][indices_correctors]

    n_monitors   = len(monitor_names)
    n_correctors = len(corrector_names)

    bet_prod = np.atleast_2d(bet_monitors).T @ np.atleast_2d(bet_correctors)
    # Broadcasting avoids two full-size temporary tiled arrays.
    mu_diff = mu_monitor[:, None] - mux_correctors[None, :]

    if mode == 'open':
        mu_diff[mu_diff < 0] = 0
        response_matrix = (np.sqrt(bet_prod) * np.sin(2 * np.pi * np.abs(mu_diff)))
    elif mode == 'closed':
        #tune = tw.qx
        if plane == 'x':
            tune = tw.qx
        elif plane == 'y':
            tune = tw.qy
            
        response_matrix = (np.sqrt(bet_prod) / 2 / np.sin(np.pi * tune)
                           * np.cos(np.pi * tune - 2 * np.pi * np.abs(mu_diff)))
    return response_matrix


class OrbitCorrectionSinglePlane:

    def __init__(self, line, plane, monitor_names, corrector_names,
                 start=None, end=None, twiss_table=None, n_micado=None,
                 n_singular_values=None, rcond=None, reference_orbit=None):

        assert plane in ['x', 'y']
        self.twiss_table = twiss_table
        if twiss_table is not None:
            assert twiss_table.reference_frame == 'proper'
        self.reference_orbit = reference_orbit

        if start is None:
            assert end is None
            self.mode = 'closed'
            if self.twiss_table is None:
                self.twiss_table = line.twiss4d(reverse=False)
        else:
            assert end is not None
            self.mode = 'open'
            if self.twiss_table is None:
                self.twiss_table = line.twiss4d(
                    start=start, end=end,
                    init=xt.TwissInit(W_matrix=np.eye(6),
                                      particle_on_co=line.build_particles(
                                          x=0, y=0, px=0, py=0, zeta=0, delta=0),
                                      element_name=start),
                    reverse=False)

        if corrector_names is None:
            corr_names_from_line = getattr(line, f'steering_correctors_{plane}')
            assert corr_names_from_line is not None
            if start is not None:
                corrector_names = [nn for nn in corr_names_from_line
                                   if nn in self.twiss_table.name]
            else:
                corrector_names = corr_names_from_line

        if monitor_names is None:
            monitor_names = getattr(line, f'steering_monitors_{plane}')
            assert monitor_names is not None
            if start is not None:
                monitor_names = [nn for nn in monitor_names
                                 if nn in self.twiss_table.name]

        assert len(monitor_names) > 0
        assert len(corrector_names) > 0

        self.line            = line
        self.plane           = plane
        self.monitor_names   = monitor_names
        self.corrector_names = corrector_names
        self.start           = start
        self.end             = end
        self.n_micado        = n_micado
        self.rcond           = rcond
        self.n_singular_values = n_singular_values

        self.response_matrix = _build_response_matrix(
            plane=self.plane, tw=self.twiss_table,
            monitor_names=self.monitor_names,
            corrector_names=self.corrector_names, mode=self.mode)

        U, S, Vt = np.linalg.svd(self.response_matrix, full_matrices=False)
        self.singular_values      = S
        self.singular_vectors_out = U
        self.singular_vectors_in  = Vt

        tw_table_local = self.twiss_table.rows[start:end]
        self._indices_monitor    = tw_table_local.rows.indices[self.monitor_names]
        self._indices_correctors = tw_table_local.rows.indices[self.corrector_names]
        self.s_correctors        = tw_table_local.s[self._indices_correctors]
        self.s_monitors          = tw_table_local.s[self._indices_monitor]

        self._add_correction_knobs()

    def set_reference_orbit_from_twiss(self, tw):
        self.reference_orbit = tw[self.plane][self._indices_monitor]

    def _compute_tw_orbit(self):
        twinit = None
        if self.mode == 'open':
            twinit = xt.TwissInit(
                W_matrix=np.eye(6),
                particle_on_co=self.line.build_particles(
                    x=0, y=0, px=0, py=0, zeta=0, delta=0),
                element_name=self.start)
        return self.line.twiss4d(only_orbit=True, start=self.start,
                                 end=self.end, init=twinit, reverse=False)

    def _measure_position(self, tw_orbit=None):
        if tw_orbit is None:
            tw_orbit = self._compute_tw_orbit()
        position = tw_orbit[self.plane][self._indices_monitor]
        if self.reference_orbit is not None:
            assert len(self.reference_orbit) == len(position)
            position = position - self.reference_orbit
        return position

    def _compute_correction(self, position, n_micado=None,
                            n_singular_values=None, rcond=None, gain=1):
        if rcond is None:
            rcond = self.rcond
        if n_singular_values is None:
            n_singular_values = self.n_singular_values
        if n_micado is None:
            n_micado = self.n_micado
        return _compute_correction(
            position,
            response_matrix=(self.singular_vectors_out,
                             self.singular_values,
                             self.singular_vectors_in),
            n_micado=n_micado, rcond=rcond,
            n_singular_values=n_singular_values, gain=gain)

    def _add_correction_knobs(self):
        self.correction_knobs = []
        for nn_kick in self.corrector_names:
            corr_knob_name = f'orbit_corr_{nn_kick}_{self.plane}'
            assert hasattr(self.line[nn_kick], 'knl')
            assert hasattr(self.line[nn_kick], 'ksl')
            if corr_knob_name not in self.line.vars:
                self.line.vars[corr_knob_name] = 0
            if self.plane == 'x':
                if (self.line.element_refs[nn_kick].knl[0]._expr is None or
                    (self.line.vars[corr_knob_name]
                     not in self.line.element_refs[nn_kick].knl[0]._expr._get_dependencies())):
                    if self.line.element_refs[nn_kick].knl[0]._expr is not None:
                        self.line.element_refs[nn_kick].knl[0] -= (
                            self.line.vars[f'orbit_corr_{nn_kick}_x'])
                    else:
                        val = self.line.element_refs[nn_kick].knl[0]._value
                        if hasattr(val, 'get'):
                            val = val.get()
                        self.line.element_refs[nn_kick].knl[0] = val - (
                            self.line.vars[f'orbit_corr_{nn_kick}_x'])
            elif self.plane == 'y':
                if (self.line.element_refs[nn_kick].ksl[0]._expr is None or
                    (self.line.vars[corr_knob_name]
                     not in self.line.element_refs[nn_kick].ksl[0]._expr._get_dependencies())):
                    if self.line.element_refs[nn_kick].ksl[0]._expr is not None:
                        self.line.element_refs[nn_kick].ksl[0] += (
                            self.line.vars[f'orbit_corr_{nn_kick}_y'])
                    else:
                        val = self.line.element_refs[nn_kick].ksl[0]._value
                        if hasattr(val, 'get'):
                            val = val.get()
                        self.line.element_refs[nn_kick].ksl[0] = val + (
                            self.line.vars[f'orbit_corr_{nn_kick}_y'])
            self.correction_knobs.append(corr_knob_name)

    def _apply_correction(self, correction=None):
        if correction is None:
            correction = self.correction
        for nn_knob, kick in zip(self.correction_knobs, correction):
            self.line.vars[nn_knob] += kick

    def get_kick_values(self):
        return np.array([self.line.vv[nn_knob] for nn_knob in self.correction_knobs])

    def clear_correction_knobs(self):
        for nn_knob in self.correction_knobs:
            self.line.vars[nn_knob] = 0


class TrajectoryCorrection:

    def __init__(self, line, start=None, end=None, twiss_table=None,
                 monitor_names_x=None, corrector_names_x=None,
                 monitor_names_y=None, corrector_names_y=None,
                 n_micado=None, n_singular_values=None, rcond=None):

        if isinstance(rcond, (tuple, list)):
            rcond_x, rcond_y = rcond
        else:
            rcond_x, rcond_y = rcond, rcond
        if isinstance(n_singular_values, (tuple, list)):
            n_singular_values_x, n_singular_values_y = n_singular_values
        else:
            n_singular_values_x, n_singular_values_y = n_singular_values, n_singular_values
        if isinstance(n_micado, (tuple, list)):
            n_micado_x, n_micado_y = n_micado
        else:
            n_micado_x, n_micado_y = n_micado, n_micado

        if (monitor_names_x is not None or corrector_names_x is not None
                or line.steering_correctors_x is not None
                or line.steering_monitors_x is not None):
            self.x_correction = OrbitCorrectionSinglePlane(
                line=line, plane='x', monitor_names=monitor_names_x,
                corrector_names=corrector_names_x, start=start, end=end,
                twiss_table=twiss_table, n_micado=n_micado_x,
                n_singular_values=n_singular_values_x, rcond=rcond_x)
        else:
            self.x_correction = None

        if (monitor_names_y is not None or corrector_names_y is not None
                or line.steering_correctors_y is not None
                or line.steering_monitors_y is not None):
            self.y_correction = OrbitCorrectionSinglePlane(
                line=line, plane='y', monitor_names=monitor_names_y,
                corrector_names=corrector_names_y, start=start, end=end,
                twiss_table=twiss_table, n_micado=n_micado_y,
                n_singular_values=n_singular_values_y, rcond=rcond_y)
        else:
            self.y_correction = None

    def clear_correction_knobs(self):
        if self.x_correction is not None:
            self.x_correction.clear_correction_knobs()
        if self.y_correction is not None:
            self.y_correction.clear_correction_knobs()

    @property
    def line(self):
        if self.x_correction is not None:
            return self.x_correction.line
        return self.y_correction.line

    @property
    def twiss_table(self):
        if self.x_correction is not None:
            return self.x_correction.twiss_table
        return self.y_correction.twiss_table


# ══════════════════════════════════════════════════════════════════════════════
# Schedule generation
# ══════════════════════════════════════════════════════════════════════════════

def generate_schedule(num_cycles, orbit_avg_ms, orbit_flag, compute_ms,
                      pc_delay_ms, feedback_cycle_ms, frev):
    schedule = []
    for i in range(num_cycles):
        cycle_start  = i * feedback_cycle_ms
        orbit_start  = cycle_start
        orbit_end    = orbit_start + orbit_avg_ms
        compute_start = orbit_end
        compute_end  = compute_start + compute_ms
        pc_start     = compute_end
        pc_end       = pc_start + pc_delay_ms
        apply_start  = orbit_start + orbit_avg_ms + compute_ms + pc_delay_ms
        if orbit_flag == "single":
            orbit_start = orbit_end
        schedule.append({
            "cycle": i,
            "cycle_start_ms": cycle_start,
            "cycle_start_sec": cycle_start / frev,
            "compute_averaged_orbit_ms": (orbit_start, orbit_end),
            "correction_wait_ms": (compute_start, compute_end),
            "pc_wait_ms": (pc_start, pc_end),
            "apply_new_correction_start_ms": apply_start
        })
    result = pd.DataFrame(schedule)
    result["sanity_check_correction_diff_ms"] = np.diff(
        result["apply_new_correction_start_ms"], prepend=0)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Fast schedule lookup (replaces slow find_time_in_window)
# ══════════════════════════════════════════════════════════════════════════════

def find_time_in_window(time, schedule_df, column):
    """Legacy slow version — kept for compatibility."""
    for i, (start, end) in enumerate(schedule_df[column]):
        if start <= time <= end:
            return i
    return None


def find_time_in_window_fast(time_ms, starts, ends):
    """Fast vectorized version — use this in the main loop."""
    idx = np.where((starts <= time_ms) & (time_ms <= ends))[0]
    return int(idx[0]) if len(idx) > 0 else None


# ══════════════════════════════════════════════════════════════════════════════
# Corrector ramping  (with max_allowed_steps cap to prevent memory explosion)
# ══════════════════════════════════════════════════════════════════════════════

def ramp_correctors(new_max_correction_x_murad, ramp_rate_murad_s,
                    time_step_s, max_allowed_steps=None):
    target_kicks_rad = np.array(new_max_correction_x_murad) * 1e-6
    ramp_rate_rad_s  = ramp_rate_murad_s * 1e-6

    ramp_duration_s = np.abs(target_kicks_rad) / ramp_rate_rad_s
    ramp_steps      = np.ceil(ramp_duration_s / time_step_s).astype(int)
    max_steps       = int(ramp_steps.max())

    if max_allowed_steps is not None:
        max_steps = min(max_steps, max_allowed_steps)

    ramp_table = np.zeros((max_steps, len(target_kicks_rad)))
    for i, (kick, steps) in enumerate(zip(target_kicks_rad, ramp_steps)):
        steps = min(int(steps), max_steps)
        if steps >= 1:
            if steps == 1:
                ramp_table[:, i] = kick
            else:
                ramp_values = np.linspace(kick / steps, kick, steps)
                ramp_table[:steps, i] = ramp_values
                ramp_table[steps:, i] = kick

    delta_table = np.diff(ramp_table, axis=0,
                          prepend=np.zeros((1, ramp_table.shape[1])))
    return ramp_table, delta_table


# ══════════════════════════════════════════════════════════════════════════════
# Save data  (accepts pre-computed tw_orbit to avoid double twiss call)
# ══════════════════════════════════════════════════════════════════════════════

def save_data(line, correction, tw0, n_singular_values, mytime,
              tw_orbit=None,
              orbit_avg_x=None, orbit_avg_y=None,
              new_max_correction_x=None, new_max_correction_y=None):

    kicks_x = correction.x_correction.get_kick_values()
    kicks_y = correction.y_correction.get_kick_values()
    ix_bpm  = correction.x_correction._indices_monitor
    iy_bpm  = correction.y_correction._indices_monitor

    if tw_orbit is None:
        tw_orbit = line.twiss(method="4d", only_orbit=True,
                              compute_chromatic_properties=False)

    # Precomputed tw0 slices for speed
    tw0_x_bpm = tw0.x[ix_bpm]
    tw0_y_bpm = tw0.y[iy_bpm]

    x_after     = (tw_orbit.x[ix_bpm] - tw0_x_bpm).std()     * 1e6
    y_after     = (tw_orbit.y[iy_bpm] - tw0_y_bpm).std()     * 1e6
    x_after_max = np.abs(tw_orbit.x[ix_bpm] - tw0_x_bpm).max() * 1e6
    y_after_max = np.abs(tw_orbit.y[iy_bpm] - tw0_y_bpm).max() * 1e6
    x_after_min = np.abs(tw_orbit.x[ix_bpm] - tw0_x_bpm).min() * 1e6
    y_after_min = np.abs(tw_orbit.y[iy_bpm] - tw0_y_bpm).min() * 1e6
    x_element_0   = (tw_orbit.x[ix_bpm[0]]  - tw0.x[ix_bpm[0]])  * 1e6
    y_element_0   = (tw_orbit.y[iy_bpm[0]]  - tw0.y[iy_bpm[0]])  * 1e6
    x_element_end = (tw_orbit.x[ix_bpm[-1]] - tw0.x[ix_bpm[-1]]) * 1e6
    y_element_end = (tw_orbit.y[iy_bpm[-1]] - tw0.y[iy_bpm[-1]]) * 1e6

    if orbit_avg_x is not None:
        orbit_avg_x = orbit_avg_x.std() * 1e6
    if orbit_avg_y is not None:
        orbit_avg_y = orbit_avg_y.std() * 1e6
    if new_max_correction_x is not None:
        new_max_correction_x = new_max_correction_x * 1e6
    if new_max_correction_y is not None:
        new_max_correction_y = new_max_correction_y * 1e6

    return [mytime * 1e3,
            x_after, y_after, kicks_x * 1e6, kicks_y * 1e6,
            x_after_max, y_after_max,
            x_after_min, y_after_min,
            n_singular_values, orbit_avg_x, orbit_avg_y,
            x_element_0, y_element_0, x_element_end, y_element_end,
            new_max_correction_x, new_max_correction_y]


# ══════════════════════════════════════════════════════════════════════════════
# FCC-ee specific: arc region selection
# ══════════════════════════════════════════════════════════════════════════════

def get_fcc_arc_regions(tt, include_ds=True):
    """
    Returns list of (s_start, s_end) tuples for arc (+DS) regions of FCC-ee.
    include_ds=True  → arc + dispersion suppressor (recommended for feedback)
    include_ds=False → pure arc only
    """
    tt_markers = tt.rows[tt.element_type == 'Marker']

    def get_s(name):
        return float(tt_markers.rows[name].s[0])

    ip_names = ['ipa', 'ipb', 'ipd', 'ipf', 'ipg', 'iph', 'ipj', 'ipl']
    arc_regions = []

    for i, ip in enumerate(ip_names):
        next_ip = ip_names[(i + 1) % len(ip_names)]
        if include_ds:
            s_start = get_s(f'end_straight_start_ds_{ip}')
            s_end   = get_s(f'end_ds_start_straight_{next_ip}')
        else:
            s_start = get_s(f'end_ds_start_arc_{ip}')
            s_end   = get_s(f'end_arc_start_ds_{next_ip}')
        arc_regions.append((s_start, s_end))

    return arc_regions


def in_arc(s, regions):
    """Check if s-position is inside any arc region (handles wrap-around)."""
    for s_start, s_end in regions:
        if s_start <= s_end:
            if s_start <= s <= s_end:
                return True
        else:  # wrap-around (last arc crosses s=0)
            if s >= s_start or s <= s_end:
                return True
    return False


def filter_to_arc(tt_elements, arc_regions):
    """Return mask selecting elements inside arc regions."""
    return np.array([in_arc(s, arc_regions) for s in tt_elements.s])


# ══════════════════════════════════════════════════════════════════════════════
# FCC-ee specific: feedback gains from latency
# ══════════════════════════════════════════════════════════════════════════════

def compute_feedback_gains(orbit_ms, compute_ms, pc_ms, BW, Gf, verbose=True):
    """
    Compute PI feedback gains from latency components.

    OLBW = 1/(2π * (orbit_ms + compute_ms))  [measurement + compute only]
    Total feedback cycle = orbit_ms + compute_ms + pc_ms
    """
    OLBW        = 1 / (2 * np.pi * (orbit_ms + compute_ms) * 1e-3)
    feedback_ms = orbit_ms + compute_ms + pc_ms
    Kp          = Gf * BW / OLBW
    Ki          = Gf * BW * 2 * np.pi
    Ki_Ts       = Ki * feedback_ms * 1e-3

    if verbose:
        print(f"OLBW:        {OLBW:.2f} Hz")
        print(f"feedback_ms: {feedback_ms:.1f} ms")
        print(f"Kp:          {Kp:.4f}")
        print(f"Ki:          {Ki:.4f}")
        print(f"Ki*Ts:       {Ki_Ts:.4f}  ({'STABLE' if Ki_Ts < 1 else 'UNSTABLE!'})")

    return OLBW, feedback_ms, Kp, Ki
