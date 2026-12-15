def _gap(text, width):
    return text if len(text) >= width else text.rjust(width)


def eta_text(value):
    if value is None:
        return _gap('--', 8)
    return f'{max(0.0, float(value)):7.2f}s'


def pct_text(value):
    if value is None:
        return _gap('--', 9)
    return f'{100.0 * float(value):+8.2f}%'


def ms_text(seconds):
    if seconds is None:
        return _gap('--', 8)
    ms = 1000.0 * float(seconds)
    if ms < 10.0:
        text = f'{ms:.1f} ms'
    elif seconds < 1.0:
        text = f'{ms:.0f} ms'
    else:
        text = f'{float(seconds):.2f} s'
    return _gap(text, 8)


def status_text(snap):
    if snap.get('acq_n') is None:
        sweep = 'sweep ----/----'
    else:
        sweep = f"sweep {int(snap['acq_n']):04d}/{int(snap['acq_need']):04d}"
    pq = snap.get('pq')
    lines = (
        f"edge {int(snap['edge']):06d}   "
        f"RF {int(snap['rf_pending']):02d}  ETA {eta_text(snap.get('rf_eta'))}   "
        f"NMR {int(snap['nmr_pending']):02d}  ETA {eta_text(snap.get('nmr_eta'))}   "
        f"{sweep}",
        f"P {pct_text(None if pq is None else pq[0])}   "
        f"Q {pct_text(None if pq is None else pq[1])}   "
        f"true P {pct_text(snap.get('true_p'))}   true Q {pct_text(snap.get('true_q'))}",
        f"P/Q infer {ms_text(snap.get('pq_dt'))}   "
        f"program infer {ms_text(snap.get('pulse_dt'))}   "
        f"send {float(snap.get('rf_delay', 0.0)):5.2f} s",
    )
    return '\n'.join(lines)