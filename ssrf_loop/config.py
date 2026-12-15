from ssrf_loop.constants import NMR_PORT


class Cfg:
    def __init__(self):
        self.period = 0.5
        self.rf_delay = 0.4
        self.sweeps = 1
        self.sweep_delay = 0.065
        self.nmr_noise = 0.0
        self.sim_step = 1.0
        self.p0 = None
        self.ssrf = True
        self.afp = False
        self.dnp = False
        self.instrument = False
        self.nmr_port = NMR_PORT
        self.gen_addr = ''
        self.paused = False