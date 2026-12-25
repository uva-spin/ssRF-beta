from ssrf_loop.constants import DEFAULT_GEN_ADDR, NMR_OVERHEAD_S, NMR_PORT
from ssrf_loop.generator import GEN_MODE_TCP


class Cfg:
    def __init__(self):
        self.period = 0.5
        self.rf_delay = 0.4
        self.rf_delay_std = 0.0
        self.sweeps = 1
        self.sweep_delay = 0.065
        self.sweep_delay_std = 0.0
        self.nmr_overhead = NMR_OVERHEAD_S
        self.nmr_noise = 0.0
        self.sim_step = 1.0
        self.p0 = None
        self.ssrf = True
        self.afp = False
        self.dnp = False
        self.instrument = False
        self.nmr_port = NMR_PORT
        self.gen_addr = DEFAULT_GEN_ADDR
        self.gen_send_mode = GEN_MODE_TCP
        self.gen_rf_seconds = 30.0
        self.gen_bin_us = 51.0
        self.gen_step_us = 15.0
        self.model_input = 'real'  # instrument loop: 'real' (LabVIEW's spectrum) or 'sim' (the simulated sample)
        self.gen_auto = 'hold'  # instrument loop: 'hold' (Send button) or 'every' NMR exp loop
        self.paused = False