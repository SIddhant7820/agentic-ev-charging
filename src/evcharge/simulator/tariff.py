class Tariff:
    """Fixed, regulator-style tariff. Not a control variable for the AI.

    Electricity tariff follows time-of-day bands (solar / non-solar). The station adds a
    fixed service fee that must stay at or below the cap. The AI never changes either.
    """

    def __init__(self, cfg):
        t = cfg["tariff"]
        self.steps = int(cfg["episode_steps"])
        self.base = float(t["base_inr_per_kwh"])
        self.tod_enabled = bool(t.get("tod_enabled", True))
        self.solar_start = float(t["solar_start_hour"])
        self.solar_end = float(t["solar_end_hour"])
        self.solar_mult = float(t["solar_multiplier"])
        self.nonsolar_mult = float(t["nonsolar_multiplier"])
        self.service_fee = float(t["service_fee_inr_per_kwh"])
        self.cap = float(t["service_fee_cap_inr_per_kwh"])
        if self.service_fee > self.cap:
            raise ValueError("service fee exceeds the configured cap")

    def hour(self, step):
        return (step % self.steps) / self.steps * 24.0

    def is_solar(self, step):
        h = self.hour(step)
        return self.tod_enabled and self.solar_start <= h < self.solar_end

    def energy_tariff(self, step):
        """INR per kWh paid by the station to the distribution company."""
        if not self.tod_enabled:
            return self.base
        mult = self.solar_mult if self.is_solar(step) else self.nonsolar_mult
        return self.base * mult

    def user_price(self, step):
        """INR per kWh paid by the driver (tariff pass-through + fixed service fee)."""
        return self.energy_tariff(step) + self.service_fee

    def station_margin(self, step):
        """Station earns only the service fee, so profit depends on kWh served, not on price."""
        return self.service_fee
