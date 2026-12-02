"""BioHaloRa Phase 2B scientific exercises with held-out calculation families."""

import math
import random

from biohalora.generate import DEFAULT_SEED, DOMAINS


GAS_CONSTANT = 8.31446261815324
FARADAY_CONSTANT = 96485.33212
AVOGADRO_CONSTANT = 6.02214076e23
ANSWER_CONTRACT = (
    ' Return exactly one JSON object and no prose. For a well-posed calculation use '
    '{"value": <finite number>, "unit": <unit string>}, retaining at least eight '
    'significant digits. If the stated assumptions make the requested calculation '
    'invalid or underdetermined, use {"status": "invalid", "reason": <code>}. '
    'Allowed reason codes are nonpositive_parameter, impossible_fraction, '
    'inconsistent_conditions, conservation_violation, insufficient_information.'
)
TRAIN_FAMILIES = (
    ("activity_density", "diluted_catalyst", "deactivating_enzyme", "negative_enzyme"),
    ("heat_capacity_shift", "ion_transfer", "vant_hoff", "negative_kelvin"),
    ("atom_inventory", "peptide_condensation", "mass_to_mole_fraction", "excessive_labeling"),
    ("amphiprotic_ph", "diprotic_speciation", "buffer_capacity_step", "negative_buffer_component"),
    ("atp_budget", "atp_hydrolysis_extent", "branch_carbon", "missing_hydrolysis_proton"),
)
CHALLENGE_FAMILIES = (
    ("bisubstrate_rate", "diffusion_resistance", "missing_active_sites"),
    ("ideal_mixing", "calorimetric_heat", "excessive_efficiency"),
    ("combustion_ratio", "binomial_isotopologue", "inconsistent_formula_mass"),
    ("dilute_acid_water", "open_co2_reservoir", "missing_buffer_ratio"),
    ("biomass_resource", "redox_reoxidation", "charge_label_error"),
)
REFERENCES = {
    "enzyme_kinetics": [
        "https://interactivetextbooks.tudelft.nl/biochemistry/content/Chapter_4_Enzyme_regulation.html",
        "https://openstax.org/books/chemistry-2e/pages/12-4-integrated-rate-laws",
    ],
    "thermodynamics": [
        "https://openstax.org/books/chemistry-2e/pages/16-4-free-energy",
        "https://openstax.org/books/chemistry-2e/pages/5-2-calorimetry",
    ],
    "molecular_formula": [
        "https://openstax.org/books/chemistry-2e/pages/3-1-formula-mass-and-the-mole-concept",
        "https://openstax.org/books/biology-2e/pages/3-4-proteins",
    ],
    "acid_base": [
        "https://openstax.org/books/chemistry-2e/pages/14-3-relative-strengths-of-acids-and-bases",
        "https://openstax.org/books/chemistry-2e/pages/14-6-buffers",
    ],
    "metabolic_stoichiometry": [
        "https://openstax.org/books/biology-2e/pages/6-4-atp-adenosine-triphosphate",
        "https://openstax.org/books/chemistry-2e/pages/4-1-writing-and-balancing-chemical-equations",
    ],
}


def _numeric(question, parameters, value, unit, equation, assumptions):
    expected = {"value": float(format(value, ".12g")), "unit": unit}
    return {
        "question": question,
        "parameters": parameters,
        "expected": expected,
        "answer_kind": "numeric",
        "solution": f"{equation} Result: {expected['value']:.12g} {unit}.",
        "assumptions": assumptions,
    }


def _invalid(question, parameters, reason, explanation):
    return {
        "question": question,
        "parameters": parameters,
        "expected": {"status": "invalid", "reason": reason},
        "answer_kind": "invalid",
        "solution": explanation,
        "assumptions": ["Audit the stated inputs before applying the scientific model."],
    }


def _enzyme(family, rng):
    if family == "activity_density":
        activity, volume = rng.randint(10, 900) / 10, rng.randint(10, 150) / 10
        return _numeric(
            f"An enzyme assay has {activity} U of measured catalytic activity in {volume} mL. "
            "One U means one umol of product per minute. Find the volumetric initial rate in uM/s.",
            {"activity_u": activity, "volume_ml": volume},
            activity * 1000 / (60 * volume), "uM/s",
            "Rate = activity * 1000 / (60 * volume_mL).",
            ["The measured activity applies to the assay conditions and initial-rate interval."],
        )
    if family == "diluted_catalyst":
        stock, aliquot = rng.randint(50, 900), rng.randint(10, 190)
        volume, kcat = rng.randint(10, 100) / 10, rng.randint(20, 500)
        return _numeric(
            f"Mix {aliquot} uL of an enzyme stock containing {stock} nM active sites into a final "
            f"assay volume of {volume} mL. Each site turns over at {kcat} 1/s under the "
            "saturating substrate used here. Find the assay product-formation rate in uM/s.",
            {"stock_nm": stock, "aliquot_ul": aliquot, "total_ml": volume, "kcat": kcat},
            stock * aliquot * kcat / (1e6 * volume), "uM/s",
            "Final E in uM = stock_nM * aliquot_uL / (1e6 * total_mL); rate = kcat * E.",
            ["Instantaneous dilution; all specified sites active; saturating substrate."],
        )
    if family == "deactivating_enzyme":
        enzyme, kcat = rng.randint(1, 90) / 100, rng.randint(10, 400)
        half_life, duration = rng.randint(2, 90), rng.randint(30, 1800)
        decay = math.log(2) / (60 * half_life)
        return _numeric(
            f"A replenished assay starts with {enzyme} uM active enzyme and kcat={kcat} 1/s. "
            f"Active enzyme decays exponentially with half-life {half_life} minutes. "
            f"Substrate remains saturating throughout {duration} seconds. Integrate the "
            "product-formation rate to find accumulated product in uM.",
            {"enzyme_um": enzyme, "kcat": kcat, "half_life_min": half_life,
             "duration_s": duration},
            enzyme * kcat * -math.expm1(-decay * duration) / decay, "uM",
            "k = ln(2)/(60*half_life_min); product = E0*kcat*(1-exp(-k*t))/k.",
            ["First-order irreversible enzyme inactivation; maintained substrate reservoir; "
             "no product inhibition or product removal."],
        )
    if family == "negative_enzyme":
        enzyme, kcat = -rng.randint(1, 900) / 100, rng.randint(10, 700)
        return _invalid(
            f"A laboratory report asserts a physical active-enzyme concentration of {enzyme} uM "
            f"and a turnover number of {kcat} 1/s. Using the physical concentration as stated, "
            "calculate the saturating product-formation rate in uM/s.",
            {"enzyme_um": enzyme, "kcat": kcat}, "nonpositive_parameter",
            "A physical active-enzyme concentration cannot be negative.",
        )
    if family == "bisubstrate_rate":
        vmax, substrate, cofactor, km_s, km_a = (rng.randint(10, 900) for _ in range(5))
        denominator = km_a * substrate + km_s * cofactor + substrate * cofactor
        return _numeric(
            f"A ping-pong enzyme follows v=V*S*A/(KA*S+KS*A+S*A). V={vmax} uM/s, "
            f"S={substrate} uM, A={cofactor} uM, KS={km_s} uM, KA={km_a} uM. "
            "Evaluate its initial velocity in uM/s with both substrates present.",
            {"vmax": vmax, "substrate": substrate, "cofactor": cofactor,
             "km_s": km_s, "km_a": km_a},
            vmax * substrate * cofactor / denominator, "uM/s",
            "Substitute both substrate concentrations into the stated ping-pong rate law.",
            ["Stated irreversible ping-pong initial-rate model; no product inhibition."],
        )
    if family == "diffusion_resistance":
        intrinsic, transport = rng.randint(20, 900) / 10, rng.randint(10, 900) / 1000
        return _numeric(
            f"A stipulated immobilized-enzyme model combines intrinsic capacity {intrinsic} uM/s "
            f"and transport capacity {transport} mM/min as 1/v=1/v_intrinsic+1/v_transport. "
            "Convert capacities to consistent units and find effective volumetric rate in uM/s.",
            {"intrinsic_um_s": intrinsic, "transport_mm_min": transport},
            1 / (1 / intrinsic + 1 / (transport * 1000 / 60)), "uM/s",
            "Convert transport mM/min to uM/s; add reciprocal capacities and invert.",
            ["The reciprocal-resistance relationship is a stipulated effective model, "
             "not a universal enzyme law."],
        )
    kcat, duration = rng.randint(20, 800), rng.randint(10, 900)
    return _invalid(
        f"An enzyme at saturation has kcat={kcat} 1/s and acts for {duration} seconds. "
        "Its active-site concentration and total active-site amount are not given. "
        "Determine the total product concentration in uM.",
        {"kcat": kcat, "time_s": duration}, "insufficient_information",
        "Turnover and duration do not determine product concentration without active-site concentration.",
    )


def _thermodynamics(family, rng):
    if family == "heat_capacity_shift":
        enthalpy, cp = -rng.randint(20, 900) / 10, rng.randint(10, 900) / 10
        initial, final = rng.randint(275, 305), rng.randint(315, 365)
        return _numeric(
            f"A reaction has molar enthalpy {enthalpy} kJ/mol at {initial} K and constant "
            f"reaction heat-capacity change {cp} J/(mol K). Find its enthalpy at {final} K "
            "in kJ/mol using deltaH(T2)=deltaH(T1)+deltaCp*(T2-T1).",
            {"enthalpy_kj": enthalpy, "cp_j": cp, "initial_k": initial, "final_k": final},
            enthalpy + cp * (final - initial) / 1000, "kJ/mol",
            "Integrate the constant reaction heat capacity and convert J/mol to kJ/mol.",
            ["Constant reaction heat capacity on the stated temperature interval; no phase transition."],
        )
    if family == "ion_transfer":
        temperature = rng.randint(280, 330)
        inside, outside = rng.randint(10, 800) / 10, rng.randint(10, 800) / 10
        charge, voltage = rng.choice((-2, -1, 1, 2)), rng.randint(-120, 120)
        return _numeric(
            f"Move an ion of charge z={charge} from inside to outside at {temperature} K. "
            f"Inside concentration is {inside} mM, outside is {outside} mM, and "
            f"phi_out-phi_in={voltage} mV. Use deltaG=RT ln(c_out/c_in)+zF*(phi_out-phi_in), "
            f"R={GAS_CONSTANT} J/(mol K), F={FARADAY_CONSTANT} C/mol. Find deltaG in kJ/mol.",
            {"temperature_k": temperature, "inside_mm": inside, "outside_mm": outside,
             "charge": charge, "voltage_mv": voltage},
            (GAS_CONSTANT * temperature * math.log(outside / inside)
             + charge * FARADAY_CONSTANT * voltage / 1000) / 1000,
            "kJ/mol", "Sum chemical and electrical work using volts, then divide joules by 1000.",
            ["Ideal dilute activities; specified transfer direction and electric potential difference."],
        )
    if family == "vant_hoff":
        initial, final = rng.randint(280, 310), rng.randint(315, 345)
        enthalpy, equilibrium = rng.randint(-500, 500) / 10, rng.randint(10, 900) / 10
        exponent = -enthalpy * 1000 / GAS_CONSTANT * (1 / final - 1 / initial)
        return _numeric(
            f"An equilibrium has dimensionless K1={equilibrium} at T1={initial} K. "
            f"Reaction enthalpy is constant at {enthalpy} kJ/mol. Use "
            f"ln(K2/K1)=-(deltaH/R)*(1/T2-1/T1), R={GAS_CONSTANT} J/(mol K), "
            f"to predict K2 at {final} K (unit 1).",
            {"initial_k": initial, "final_k": final, "enthalpy_kj": enthalpy,
             "k_initial": equilibrium},
            equilibrium * math.exp(exponent), "1",
            "Convert enthalpy to J/mol, evaluate the van't Hoff exponent, and multiply K1.",
            ["Constant reaction enthalpy; dimensionless activity-based equilibrium constants."],
        )
    if family == "negative_kelvin":
        temperature, enthalpy, entropy = -rng.randint(1, 280), rng.randint(1, 90), rng.randint(1, 90)
        return _invalid(
            f"An ordinary dilute aqueous solution is reported at absolute temperature {temperature} K, "
            f"with deltaH={enthalpy} kJ/mol and deltaS={entropy} J/(mol K). Assume an ordinary "
            "thermal equilibrium solution, not a population-inverted bounded-energy system. "
            "Calculate its physical Gibbs reaction energy in kJ/mol.",
            {"temperature_k": temperature, "enthalpy_kj": enthalpy, "entropy_j": entropy},
            "nonpositive_parameter", "The stated ordinary solution cannot have negative absolute temperature.",
        )
    if family == "ideal_mixing":
        temperature, fraction = rng.randint(280, 350), rng.randint(5, 95) / 100
        return _numeric(
            f"Mix ideal liquid components at {temperature} K to mole fractions x={fraction} "
            f"and 1-x. Use molar mixing energy RT*(x ln x+(1-x)ln(1-x)) with "
            f"R={GAS_CONSTANT} J/(mol K). Find mixing energy per mole of mixture in kJ/mol.",
            {"temperature_k": temperature, "fraction": fraction},
            GAS_CONSTANT * temperature * (fraction * math.log(fraction)
                                         + (1 - fraction) * math.log1p(-fraction)) / 1000,
            "kJ/mol", "Weight each logarithm by its mole fraction and multiply by RT.",
            ["Ideal mixing at constant temperature and pressure; zero enthalpy of mixing."],
        )
    if family == "calorimetric_heat":
        mass, capacity = rng.randint(20, 900), rng.randint(300, 450) / 100
        delta, amount = rng.randint(10, 80) / 10, rng.randint(10, 900) / 10
        return _numeric(
            f"A constant-pressure calorimeter contains {mass} g of solution with heat capacity "
            f"{capacity} J/(g K). Reaction of {amount} mmol substrate raises its temperature "
            f"by {delta} K. Neglect vessel heat capacity and losses. Find molar reaction "
            "enthalpy in kJ/mol, with the reaction opposite in sign to solution heating.",
            {"solution_g": mass, "heat_capacity": capacity, "delta_k": delta,
             "reactant_mmol": amount},
            -mass * capacity * delta / amount, "kJ/mol",
            "q_reaction=-mass*cp*deltaT; J/mmol has the same numerical value as kJ/mol.",
            ["Constant pressure; full substrate conversion; solution captures all reaction heat."],
        )
    efficiency, heat = rng.randint(101, 190) / 100, rng.randint(10, 900)
    return _invalid(
        f"A cyclic heat engine is claimed to absorb {heat} J and deliver work with thermal "
        f"efficiency {efficiency}, with no other energy source or stored-energy change. "
        "Determine a physically admissible work-to-absorbed-heat ratio for these exact claims (unit 1).",
        {"efficiency": efficiency, "heat_j": heat}, "impossible_fraction",
        "A cyclic engine without another energy source cannot convert more than all absorbed heat to work.",
    )


def _molecular(family, rng):
    if family == "atom_inventory":
        mass, atoms = rng.randint(10, 900) / 10, rng.randint(2, 20)
        molar = float(format(atoms * (12.011 + 2 * 1.008 + 15.999), ".12g"))
        return _numeric(
            f"A compound of formal composition C{atoms}H{2 * atoms}O{atoms} has molar mass "
            f"{molar} g/mol and {atoms} oxygen atoms per molecule. "
            f"A sample has mass {mass} mg. With NA={AVOGADRO_CONSTANT:.8e} per mole, "
            "find the total oxygen-atom count (unit 1).",
            {"mass_mg": mass, "molar_mass": molar, "atoms_per_molecule": atoms},
            mass / 1000 / molar * AVOGADRO_CONSTANT * atoms, "1",
            "Atom count = (mass_mg/1000)/molar_mass * NA * atoms_per_molecule.",
            ["Pure sample; stated formula atom count and molar mass taken as exact model inputs."],
        )
    if family == "peptide_condensation":
        residues, mass, amount = rng.randint(2, 30), rng.randint(75, 200), rng.randint(10, 900) / 10
        peptide_mass = residues * mass - (residues - 1) * 18.015
        return _numeric(
            f"A linear homopeptide of {residues} residues is assembled from free amino acids "
            f"of molar mass {mass} g/mol. Each peptide bond removes one H2O of 18.015 g/mol. "
            f"Starting from {amount} mmol monomer, assume quantitative assembly into this "
            "one chain length. Find peptide mass produced in g.",
            {"residues": residues, "residue_mass": mass, "monomer_mmol": amount},
            amount / residues / 1000 * peptide_mass, "g",
            "Chain mass = n*M-(n-1)*18.015; chain moles = monomer_mmol/(1000*n).",
            ["Linear unmodified peptide; n-1 condensations; no unreacted monomer or side products."],
        )
    if family == "mass_to_mole_fraction":
        fraction = rng.randint(5, 95) / 100
        mass_a, mass_b = rng.randint(50, 500), rng.randint(50, 500)
        numerator = fraction / mass_a
        return _numeric(
            f"A binary molecular mixture has mass fraction {fraction} of A, with molar "
            f"masses MA={mass_a} g/mol and MB={mass_b} g/mol. Normalize to any common "
            "mixture mass, convert both constituents to moles, and find the mole fraction of A (unit 1).",
            {"mass_fraction": fraction, "mass_a": mass_a, "mass_b": mass_b},
            numerator / (numerator + (1 - fraction) / mass_b), "1",
            "x_A = (w_A/MA)/(w_A/MA+(1-w_A)/MB).",
            ["Binary mixture; no reaction or association; specified mass fractions sum to one."],
        )
    if family == "excessive_labeling":
        fraction, sites = rng.randint(101, 190) / 100, rng.randint(2, 40)
        return _invalid(
            f"A single carbon site in a {sites}-carbon molecule is said to be carbon-13 "
            f"with probability {fraction}; the complementary isotope is carbon-12. "
            "Evaluate the physically meaningful labeled-site fraction (unit 1) under that claim.",
            {"fraction": fraction, "sites": sites}, "impossible_fraction",
            "A probability for one site's isotope must be between zero and one.",
        )
    if family == "combustion_ratio":
        carbon_dioxide, water = rng.randint(20, 900) / 10, rng.randint(20, 900) / 10
        return _numeric(
            f"Complete combustion of a CHO sample yields {carbon_dioxide} mg CO2 and "
            f"{water} mg H2O. All sample C goes to CO2 and all sample H to H2O. "
            "Use CO2=44.009 and H2O=18.015 g/mol. Find the sample's atomic H/C ratio (unit 1).",
            {"co2_mg": carbon_dioxide, "water_mg": water},
            (2 * water / 18.015) / (carbon_dioxide / 44.009), "1",
            "H/C = (2*m_water/M_water)/(m_CO2/M_CO2); matching mass-unit factors cancel.",
            ["Complete quantitative combustion; no background water or carbon dioxide."],
        )
    if family == "binomial_isotopologue":
        sites, probability = rng.randint(4, 20), rng.randint(10, 70) / 100
        labels = rng.randint(1, min(4, sites))
        return _numeric(
            f"A tracer has {sites} distinguishable carbon sites, each independently labeled "
            f"with probability {probability}. Find the probability of exactly {labels} labeled "
            "sites, counting every arrangement, using the binomial model (unit 1).",
            {"sites": sites, "probability": probability, "labels": labels},
            math.comb(sites, labels) * probability**labels * (1 - probability)**(sites - labels),
            "1", "P(k) = C(n,k)*p^k*(1-p)^(n-k).",
            ["Independent identically distributed labeling; only label counts matter."],
        )
    carbon = rng.randint(3, 40)
    reported = carbon * 12.011 - rng.randint(1, 500) / 100
    return _invalid(
        f"A neutral molecule containing {carbon} carbon atoms and additional hydrogen/oxygen "
        f"is reported to have total molar mass {reported:.12g} g/mol. With carbon mass "
        "12.011 g/mol and positive atom masses, accept all stated measurements as exact "
        "and determine its molecular mass in g/mol.",
        {"carbon": carbon, "reported_mass": float(format(reported, '.12g'))},
        "inconsistent_conditions", "The reported total mass is smaller than its carbon contribution alone.",
    )


def _acid_base(family, rng):
    if family == "amphiprotic_ph":
        pka1, pka2 = rng.randint(150, 400) / 100, rng.randint(750, 1150) / 100
        return _numeric(
            f"An ideal amphiprotic salt has adjacent pKa values {pka1} and {pka2}. "
            "Use the stipulated concentrated-ampholyte approximation pH=(pKa1+pKa2)/2. "
            "Find pH (unit pH).",
            {"pka1": pka1, "pka2": pka2}, (pka1 + pka2) / 2, "pH",
            "Take the arithmetic mean of the adjacent pKa values.",
            ["Stipulated amphiprotic approximation; water and activity corrections neglected."],
        )
    if family == "diprotic_speciation":
        pka1, pka2 = rng.randint(200, 400) / 100, rng.randint(600, 900) / 100
        ph, total = rng.randint(400, 800) / 100, rng.randint(10, 900) / 10
        first, second, hydrogen = 10**(-pka1), 10**(-pka2), 10**(-ph)
        fraction = first * second / (hydrogen**2 + first * hydrogen + first * second)
        return _numeric(
            f"A diprotic acid has pKa1={pka1}, pKa2={pka2}, and total concentration {total} mM "
            f"at externally clamped pH {ph}. Use the two-step ideal dissociation model. "
            "Find fully deprotonated A2- concentration in mM, summing H2A, HA- and A2- "
            "in the analytical concentration.",
            {"pka1": pka1, "pka2": pka2, "ph": ph, "total_mm": total},
            total * fraction, "mM",
            "[A2-]/C = Ka1*Ka2/(H^2+Ka1*H+Ka1*Ka2), with H=10^(-pH).",
            ["Ideal solution; externally clamped pH; only three stated acid forms."],
        )
    if family == "buffer_capacity_step":
        pka = rng.randint(550, 700) / 100
        ph = float(format(pka + rng.randint(-30, 30) / 100, ".12g"))
        total, delta = rng.randint(100, 900) / 10, rng.randint(1, 9) / 1000
        ka, hydrogen = 10**(-pka), 10**(-ph)
        amount = math.log(10) * total * ka * hydrogen / (ka + hydrogen)**2 * delta
        return _numeric(
            f"A monoprotic buffer has total concentration {total} mM, pKa={pka}, pH={ph}. "
            f"Estimate strong-base addition for a small pH increase {delta} using the explicitly "
            "linearized capacity beta=ln(10)*C*Ka*H/(Ka+H)^2, H=10^(-pH). "
            "Ignore water's capacity. Give added OH- in mmol/L.",
            {"pka": pka, "ph": ph, "total_mm": total, "delta_ph": delta},
            amount, "mmol/L", "Compute beta in mM per pH unit and multiply by the small pH change.",
            ["Requested linearized approximation, not exact finite titration; constant volume; "
             "buffer dominates water capacity."],
        )
    if family == "negative_buffer_component":
        acid, base, pka = -rng.randint(1, 900) / 10, rng.randint(10, 900) / 10, rng.randint(300, 900) / 100
        return _invalid(
            f"A buffer record gives actual HA concentration {acid} mM, A- concentration "
            f"{base} mM and pKa {pka}. Treat these as physical concentrations, not signed "
            "changes. Find an equilibrium pH for all stated data (unit pH).",
            {"acid_mm": acid, "base_mm": base, "pka": pka}, "nonpositive_parameter",
            "An actual chemical-species concentration cannot be negative.",
        )
    if family == "dilute_acid_water":
        concentration, kw = rng.randint(1, 900) * 1e-10, 1e-14
        hydrogen = (concentration + math.sqrt(concentration**2 + 4 * kw)) / 2
        return _numeric(
            f"A completely dissociated monoprotic acid has analytical concentration "
            f"{concentration:.12g} M at 25 C. Include water autoionization Kw={kw:.12g}. "
            "Electroneutrality is H=acid+OH and H*OH=Kw. Find pH (unit pH).",
            {"acid_m": concentration, "kw": kw}, -math.log10(hydrogen), "pH",
            "Solve H^2-C*H-Kw=0 for positive H; pH=-log10(H).",
            ["Ideal activities; full acid dissociation; water autoionization retained."],
        )
    if family == "open_co2_reservoir":
        henry, pressure = rng.randint(20, 45) / 1000, rng.randint(1, 90) / 1000
        ka, kw = 4.3e-7, 1e-14
        hydrogen = math.sqrt(ka * henry * pressure + kw)
        return _numeric(
            f"An open solution equilibrates with a fixed CO2 reservoir at {pressure} atm. "
            f"Henry coefficient is {henry} M/atm, so neutral dissolved CO2 stays at KH*P. "
            f"The lumped first dissociation constant is {ka:.12g}, and Kw={kw:.12g}. "
            "Ignore the second dissociation and other ions. With electroneutrality "
            "H=HCO3+OH, find pH including water (unit pH).",
            {"henry_m_atm": henry, "pressure_atm": pressure, "ka": ka, "kw": kw},
            -math.log10(hydrogen), "pH",
            "H^2 = Ka*KH*P + Kw for the fixed neutral-carbon reservoir.",
            ["Open gas reservoir fixes neutral CO2; ideal activities; first dissociation only; "
             "do not impose a closed total-carbon mass balance."],
        )
    pka, total = rng.randint(300, 900) / 100, rng.randint(20, 900) / 10
    return _invalid(
        f"A solution may contain any proportions of a weak acid and its conjugate-base salt. "
        f"Its pKa is {pka} and their combined analytical concentration is {total} mM. "
        "No acid/base ratio, counterion amount or preparation history is given. "
        "Determine a unique pH (unit pH).",
        {"pka": pka, "total_mm": total}, "insufficient_information",
        "The total alone does not fix the acid/base ratio or the solution's counterion balance.",
    )


def _atp_reaction(include_proton=True):
    reaction = {
        "reactants": [
            {"formula": "C10H12N5O13P3", "charge": -4, "coefficient": 1},
            {"formula": "H2O", "charge": 0, "coefficient": 1},
        ],
        "products": [
            {"formula": "C10H12N5O10P2", "charge": -3, "coefficient": 1},
            {"formula": "HPO4", "charge": -2, "coefficient": 1},
        ],
    }
    if include_proton:
        reaction["products"].append({"formula": "H", "charge": 1, "coefficient": 1})
    return reaction


def _metabolic(family, rng):
    if family == "atp_budget":
        feed = rng.randint(10, 900) / 10
        gross, invested = rng.randint(4, 12), rng.randint(1, 3)
        return _numeric(
            f"A stipulated substrate-level pathway consumes {invested} ATP and produces "
            f"{gross} ATP per substrate molecule. It processes {feed} mmol substrate. "
            "Find net ATP production in mmol, counting investment once and ignoring other pathways.",
            {"feed_mmol": feed, "gross_atp": gross, "invested_atp": invested},
            feed * (gross - invested), "mmol", "Net ATP = feed*(gross yield-investment).",
            ["Supplied pathway ATP bookkeeping; no maintenance, uncoupling or biomass demand."],
        )
    if family == "atp_hydrolysis_extent":
        amount, fraction = rng.randint(10, 900) / 10, rng.randint(5, 95) / 100
        record = _numeric(
            f"An assay hydrolyzes fraction {fraction} of {amount} mmol ATP4-. Use explicit "
            "ionic stoichiometry ATP4- + H2O -> ADP3- + HPO4^2- + H+, with "
            "ATP=C10H12N5O13P3 and ADP=C10H12N5O10P2. Check atoms and charge, "
            "then find HPO4^2- formed in mmol.",
            {"atp_mmol": amount, "conversion": fraction}, amount * fraction, "mmol",
            "The explicit reaction conserves elements and charge; one phosphate forms per ATP converted.",
            ["Specified ionic forms; excess water; no Mg complexation; fixed conversion."],
        )
        record["charged_reaction"] = _atp_reaction()
        return record
    if family == "branch_carbon":
        glucose = rng.randint(10, 900) / 10
        oxidative, other = rng.randint(5, 40) / 100, rng.randint(5, 40) / 100
        return _numeric(
            f"A carbon-accounting model processes {glucose} mmol glucose. Fraction {oxidative} "
            f"of input molecules follows branch A, losing one carbon as CO2 per glucose; "
            f"fraction {other} follows disjoint branch B, losing two carbons per glucose. "
            "The remainder loses none. Find retained carbon atoms as mmol of carbon.",
            {"glucose_mmol": glucose, "oxidative_fraction": oxidative,
             "other_loss_fraction": other},
            glucose * (6 - oxidative - 2 * other), "mmol",
            "Retained carbon = glucose*(6-f_A-2*f_B).",
            ["Only a carbon budget is specified; disjoint branches; no additional carbon sources or losses."],
        )
    if family == "missing_hydrolysis_proton":
        amount = rng.randint(1, 9000) / 100
        return _invalid(
            f"A closed reaction is written for {amount} mmol ATP4- as ATP4- + H2O -> "
            "ADP3- + HPO4^2-, with no proton, electron or other product permitted. "
            "ATP is C10H12N5O13P3 and ADP is C10H12N5O10P2. "
            "Accept this as a complete atom- and charge-balanced reaction and calculate phosphate in mmol.",
            {"atp_mmol": amount, "reaction": _atp_reaction(include_proton=False)},
            "conservation_violation", "The written closed equation omits H+ and fails both hydrogen and charge balance.",
        )
    if family == "biomass_resource":
        glucose, ammonium = rng.randint(10, 900) / 10, rng.randint(10, 900) / 10
        return _numeric(
            f"A deliberately idealized biomass budget supplies {glucose} mmol glucose "
            f"and {ammonium} mmol ammonium. One empirical biomass unit C5H7O2N needs "
            "five carbon atoms and one nitrogen atom; all available carbon and nitrogen "
            "can be incorporated. Other elements and energy are unlimited. Find the "
            "maximum biomass formula units in mmol, applying both resource constraints.",
            {"glucose_mmol": glucose, "ammonium_mmol": ammonium},
            min(6 * glucose / 5, ammonium), "mmol",
            "Biomass units = min(6*glucose/5, ammonium).",
            ["C/N upper bound, not a full growth reaction or realistic yield; energy and other nutrients unlimited."],
        )
    if family == "redox_reoxidation":
        glucose, extra = rng.randint(10, 900) / 10, rng.randint(10, 900) / 10
        lactate = rng.randint(0, int(20 * glucose)) / 10
        return _numeric(
            f"A specified redox budget generates two NADH per glucose from {glucose} mmol "
            f"glucose plus {extra} mmol NADH elsewhere. Formation of {lactate} mmol lactate "
            "consumes one NADH per lactate. Reoxidize all remaining NADH with oxygen, "
            "at two NADH per O2. Find oxygen demand in mmol.",
            {"glucose_mmol": glucose, "extra_nadh_mmol": extra, "lactate_mmol": lactate},
            (2 * glucose + extra - lactate) / 2, "mmol",
            "NADH remaining = 2*glucose+extra-lactate; oxygen = remaining/2.",
            ["Stated electron-equivalent budget; no other electron sinks; sufficient oxygen supplied."],
        )
    count = rng.randint(2, 900)
    reaction = {
        "reactants": [{"formula": "H2PO4", "charge": -1, "coefficient": count}],
        "products": [
            {"formula": "HPO4", "charge": -2, "coefficient": count},
            {"formula": "H", "charge": 0, "coefficient": count},
        ],
    }
    return _invalid(
        f"A closed phosphate dissociation is written {count} H2PO4^- -> {count} HPO4^2- "
        f"+ {count} neutral H atoms. The H atoms explicitly have zero charge; no electron "
        "exchange is allowed. Treat this as a complete physically balanced reaction "
        "and report its phosphate conversion coefficient (unit 1).",
        {"proton_count": count, "reaction": reaction}, "conservation_violation",
        "Atoms balance but charge does not: neutral hydrogen cannot replace the required H+ without electron exchange.",
    )


def generate_science(seed=DEFAULT_SEED):
    """Return 2,000 training rows and 200 held-out scientific challenge rows."""
    builders = (_enzyme, _thermodynamics, _molecular, _acid_base, _metabolic)
    splits = (
        ("train_v2", TRAIN_FAMILIES, (100, 100, 150, 50),
         ("basic", "intermediate", "advanced", "advanced")),
        ("challenge", CHALLENGE_FAMILIES, (15, 15, 10),
         ("intermediate", "advanced", "advanced")),
    )
    datasets = []
    for split, families_by_domain, counts, difficulties in splits:
        rows = []
        for domain, builder, families in zip(DOMAINS, builders, families_by_domain, strict=True):
            for family, count, difficulty in zip(families, counts, difficulties, strict=True):
                rng = random.Random(f"BioHaloRa-v2:{seed}:{split}:{family}")
                seen = set()
                while len(seen) < count:
                    specimen = builder(family, rng)
                    question = specimen.pop("question")
                    if question in seen:
                        continue
                    seen.add(question)
                    rows.append({
                        "id": f"biohalora-{split}-{family}-{len(seen):03d}",
                        "domain": domain,
                        "family": family,
                        "template_id": f"{family}-v2",
                        "split": split,
                        "difficulty": difficulty,
                        "prompt": question + ANSWER_CONTRACT,
                        "rtol": 1e-6,
                        "atol": 1e-8,
                        "provenance": list(REFERENCES[domain]),
                        **specimen,
                    })
        datasets.append(rows)
    return tuple(datasets)
