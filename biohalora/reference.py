"""Independent BioHaloRa reference arithmetic, separate from generation and grading."""

from decimal import Decimal, localcontext


def _decimal(value):
    return Decimal(str(value))


def _invalid_reason(family, parameters):
    if family == "negative_enzyme" and parameters["enzyme_um"] < 0:
        return "nonpositive_parameter"
    if family == "negative_kelvin" and parameters["temperature_k"] <= 0:
        return "nonpositive_parameter"
    if family == "negative_buffer_component" and parameters["acid_mm"] < 0:
        return "nonpositive_parameter"
    if family == "excessive_labeling" and not 0 <= parameters["fraction"] <= 1:
        return "impossible_fraction"
    if family == "excessive_efficiency" and not 0 <= parameters["efficiency"] <= 1:
        return "impossible_fraction"
    if family == "missing_active_sites" and "enzyme_um" not in parameters:
        return "insufficient_information"
    if family == "missing_buffer_ratio" and not {"acid_mm", "base_mm"} <= parameters.keys():
        return "insufficient_information"
    if family == "inconsistent_formula_mass":
        carbon_mass = _decimal(parameters["carbon"]) * Decimal("12.011")
        if _decimal(parameters["reported_mass"]) < carbon_mass:
            return "inconsistent_conditions"
    if family in {"missing_hydrolysis_proton", "charge_label_error"}:
        reaction = parameters["reaction"]
        charges = [sum(_decimal(s["coefficient"]) * _decimal(s["charge"])
                       for s in reaction[side]) for side in ("reactants", "products")]
        if charges[0] != charges[1]:
            return "conservation_violation"
    raise ValueError(f"Reference inputs do not establish an invalid condition: {family}")


def _numeric_reference(family, parameters):
    p = {key: _decimal(value) for key, value in parameters.items()
         if type(value) in (int, float)}
    gas = Decimal("8.31446261815324")
    faraday = Decimal("96485.33212")
    ten = Decimal(10)
    if family == "activity_density":
        return p["activity_u"] / (p["volume_ml"] / 1000) / 60, "uM/s"
    if family == "diluted_catalyst":
        enzyme_moles = p["stock_nm"] * Decimal("1e-9") * p["aliquot_ul"] * Decimal("1e-6")
        product_moles_s = enzyme_moles * p["kcat"]
        return product_moles_s / (p["total_ml"] / 1000) * 1000000, "uM/s"
    if family == "deactivating_enzyme":
        half_lives = p["duration_s"] / (60 * p["half_life_min"])
        fraction_remaining = Decimal(2) ** (-half_lives)
        mean_enzyme = p["enzyme_um"] * (1 - fraction_remaining) / (half_lives * Decimal(2).ln())
        return mean_enzyme * p["duration_s"] * p["kcat"], "uM"
    if family == "bisubstrate_rate":
        saturation_penalty = 1 + p["km_s"] / p["substrate"] + p["km_a"] / p["cofactor"]
        return p["vmax"] / saturation_penalty, "uM/s"
    if family == "diffusion_resistance":
        transport = p["transport_mm_min"] * 1000 / 60
        intrinsic = p["intrinsic_um_s"]
        return intrinsic * transport / (intrinsic + transport), "uM/s"
    if family == "heat_capacity_shift":
        initial_j = p["enthalpy_kj"] * 1000
        sensible_j = p["cp_j"] * p["final_k"] - p["cp_j"] * p["initial_k"]
        return (initial_j + sensible_j) / 1000, "kJ/mol"
    if family == "ion_transfer":
        chemical_j = gas * p["temperature_k"] * (p["outside_mm"].ln() - p["inside_mm"].ln())
        electrical_j = p["charge"] * faraday * p["voltage_mv"] / 1000
        return (chemical_j + electrical_j) / 1000, "kJ/mol"
    if family == "vant_hoff":
        log_equilibrium = p["k_initial"].ln() + p["enthalpy_kj"] * 1000 / gas * (
            1 / p["initial_k"] - 1 / p["final_k"])
        return log_equilibrium.exp(), "1"
    if family == "ideal_mixing":
        fraction = p["fraction"]
        mixing_entropy = -gas * (fraction * fraction.ln() + (1 - fraction) * (1 - fraction).ln())
        return -p["temperature_k"] * mixing_entropy / 1000, "kJ/mol"
    if family == "calorimetric_heat":
        heat_j = p["solution_g"] * p["heat_capacity"] * p["delta_k"]
        reaction_moles = p["reactant_mmol"] / 1000
        return -heat_j / reaction_moles / 1000, "kJ/mol"
    if family == "atom_inventory":
        molecules = p["mass_mg"] / (1000 * p["molar_mass"]) * Decimal("6.02214076e23")
        return molecules * p["atoms_per_molecule"], "1"
    if family == "peptide_condensation":
        starting_g = p["monomer_mmol"] * p["residue_mass"] / 1000
        chains_mol = p["monomer_mmol"] / (1000 * p["residues"])
        water_g = chains_mol * (p["residues"] - 1) * Decimal("18.015")
        return starting_g - water_g, "g"
    if family == "mass_to_mole_fraction":
        # Work with a 100 g basis, independently of generator normalization.
        moles_a = 100 * p["mass_fraction"] / p["mass_a"]
        moles_b = 100 * (1 - p["mass_fraction"]) / p["mass_b"]
        return moles_a / (moles_a + moles_b), "1"
    if family == "combustion_ratio":
        hydrogen_moles = p["water_mg"] / 1000 / Decimal("18.015") * 2
        carbon_moles = p["co2_mg"] / 1000 / Decimal("44.009")
        return hydrogen_moles / carbon_moles, "1"
    if family == "binomial_isotopologue":
        distribution = [Decimal(1)]
        probability = p["probability"]
        for _ in range(int(p["sites"])):
            next_distribution = [Decimal(0)] * (len(distribution) + 1)
            for labels, mass in enumerate(distribution):
                next_distribution[labels] += mass * (1 - probability)
                next_distribution[labels + 1] += mass * probability
            distribution = next_distribution
        return distribution[int(p["labels"])], "1"
    if family == "amphiprotic_ph":
        hydrogen = ((ten ** (-p["pka1"])) * (ten ** (-p["pka2"]))).sqrt()
        return -hydrogen.log10(), "pH"
    if family == "diprotic_speciation":
        hydrogen = ten ** (-p["ph"])
        ka1, ka2 = ten ** (-p["pka1"]), ten ** (-p["pka2"])
        ratio_to_dianion = 1 + hydrogen / ka2 + hydrogen * hydrogen / (ka1 * ka2)
        return p["total_mm"] / ratio_to_dianion, "mM"
    if family == "buffer_capacity_step":
        base_fraction = 1 / (1 + ten ** (p["pka"] - p["ph"]))
        return ten.ln() * p["total_mm"] * base_fraction * (1 - base_fraction) * p["delta_ph"], "mmol/L"
    if family == "dilute_acid_water":
        # Solve charge balance H - Kw/H = analytical strong-acid concentration.
        lower, upper = p["acid_m"], p["acid_m"] + p["kw"].sqrt()
        for _ in range(180):
            hydrogen = (lower + upper) / 2
            if hydrogen - p["kw"] / hydrogen > p["acid_m"]:
                upper = hydrogen
            else:
                lower = hydrogen
        return -((lower + upper) / 2).log10(), "pH"
    if family == "open_co2_reservoir":
        neutral_co2 = p["henry_m_atm"] * p["pressure_atm"]
        # Charge balance: H = bicarbonate + hydroxide at fixed neutral CO2.
        numerator = p["ka"] * neutral_co2 + p["kw"]
        lower, upper = Decimal(0), Decimal(1)
        for _ in range(180):
            hydrogen = (lower + upper) / 2
            if hydrogen * hydrogen > numerator:
                upper = hydrogen
            else:
                lower = hydrogen
        return -((lower + upper) / 2).log10(), "pH"
    if family == "atp_budget":
        produced = p["feed_mmol"] * p["gross_atp"]
        consumed = p["feed_mmol"] * p["invested_atp"]
        return produced - consumed, "mmol"
    if family == "atp_hydrolysis_extent":
        remaining = p["atp_mmol"] * (1 - p["conversion"])
        return p["atp_mmol"] - remaining, "mmol"
    if family == "branch_carbon":
        input_carbon = 6 * p["glucose_mmol"]
        released = p["glucose_mmol"] * p["oxidative_fraction"]
        released += 2 * p["glucose_mmol"] * p["other_loss_fraction"]
        return input_carbon - released, "mmol"
    if family == "biomass_resource":
        carbon_units = p["glucose_mmol"] * Decimal("1.2")
        nitrogen_units = p["ammonium_mmol"]
        return min(carbon_units, nitrogen_units), "mmol"
    if family == "redox_reoxidation":
        incoming_electrons = 4 * p["glucose_mmol"] + 2 * p["extra_nadh_mmol"]
        lactate_electrons = 2 * p["lactate_mmol"]
        return (incoming_electrons - lactate_electrons) / 4, "mmol"
    if family == "michaelis_menten":
        return p["vmax"] * p["substrate"] / (p["km"] + p["substrate"]), "uM/s"
    if family == "turnover_number":
        return p["vmax"] / p["enzyme"], "1/s"
    if family == "competitive_inhibition":
        return p["vmax"] * p["substrate"] / (
            p["km"] * (1 + p["inhibitor"] / p["ki"]) + p["substrate"]), "uM/s"
    if family == "hill_cooperativity":
        exponent = int(p["hill_n"])
        substrate = p["substrate"] ** exponent
        half = p["half_saturation"] ** exponent
        return substrate / (half + substrate), "1"
    if family == "enthalpy_entropy":
        return p["enthalpy"] - p["temperature"] * p["entropy"] / 1000, "kJ/mol"
    if family == "reaction_quotient":
        return p["standard"] + gas * p["temperature"] * p["quotient"].ln() / 1000, "kJ/mol"
    if family == "redox_free_energy":
        return -p["electrons"] * faraday * p["potential"] / 1000, "kJ/mol"
    if family == "coupled_reactions":
        return p["cost"] + p["count"] * p["release"], "kJ/mol"
    if family in {"molar_mass", "carbon_mass_fraction"}:
        mass = p["carbon"] * Decimal("12.011") + p["hydrogen"] * Decimal("1.008") + p["oxygen"] * Decimal("15.999")
        if family == "molar_mass":
            return mass, "g/mol"
        return p["carbon"] * Decimal("12.011") / mass, "1"
    if family == "degree_unsaturation":
        return (2 * p["carbon"] + 2 + p["nitrogen"] - p["hydrogen"]) / 2, "1"
    if family == "isotope_mass_shift":
        return p["sites"] * p["fraction"] * p["increment"], "g/mol"
    if family == "buffer_ph":
        return p["pka"] + (p["base"] / p["acid"]).log10(), "pH"
    if family == "strong_acid_ph":
        return -p["concentration"].log10(), "pH"
    if family == "weak_acid_equilibrium":
        ka, concentration = p["ka"], p["concentration"]
        hydrogen = (-ka + (ka * ka + 4 * ka * concentration).sqrt()) / 2
        return -hydrogen.log10(), "pH"
    if family == "buffer_neutralization":
        return p["pka"] + ((p["base"] + p["added"]) / (p["acid"] - p["added"])).log10(), "pH"
    if family in {"alcohol_fermentation", "lactate_fermentation"}:
        return 2 * p["glucose"], "mmol"
    if family == "oxygen_limited_respiration":
        return 6 * min(p["glucose"], p["oxygen"] / 6), "mmol"
    if family == "sucrose_hydrolysis":
        return p["sucrose"] * p["fraction"], "mmol"
    raise ValueError(f"No independent BioHaloRa reference for family: {family}")


def solve_reference(example):
    """Compute a scientific answer from family and parameters, never the stored gold.

    Decimal arithmetic, mass/charge balances and alternative numerical solutions
    provide an independent implementation. It is not independent empirical evidence.
    """
    family, parameters = example["family"], example["parameters"]
    invalid_families = {
        "negative_enzyme", "negative_kelvin", "negative_buffer_component",
        "excessive_labeling", "excessive_efficiency", "missing_active_sites",
        "missing_buffer_ratio", "inconsistent_formula_mass", "missing_hydrolysis_proton",
        "charge_label_error",
    }
    with localcontext() as context:
        context.prec = 50
        if family in invalid_families:
            return {"status": "invalid", "reason": _invalid_reason(family, parameters)}
        value, unit = _numeric_reference(family, parameters)
        return {"value": float(value), "unit": unit}
