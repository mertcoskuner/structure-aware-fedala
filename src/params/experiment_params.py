"""Datasets, trial counts and the FedALA-SA scenario grid."""

DATASETS = ["Cora", "CiteSeer", "PubMed", "Photo", "Computers", "Chameleon", "Actor"]
REPRODUCTION_ALGORITHMS = ["fedala"]
NUM_TRIALS = 3

SCENARIOS = [
    {
        "id": "1_Baseline_10",
        "name": "Baseline (Vanilla FedALA)",
        "option": 0,
        "structure_aware": False,
        "dp_mech": "no_dp",
        "clients": 10,
    },
    {
        "id": "2_Opt1_Degree_10",
        "name": "FedALA-SA (Opt 1 - Degree)",
        "option": 1,
        "structure_aware": True,
        "dp_mech": "no_dp",
        "clients": 10,
    },
    {
        "id": "3_Opt3_Layers_10",
        "name": "FedALA-SA (Opt 3 - Layers)",
        "option": 3,
        "structure_aware": True,
        "dp_mech": "no_dp",
        "clients": 10,
    },
    {
        "id": "4_Opt2_Innovation_10",
        "name": "FedALA-SA (Opt 2 - Proximal)",
        "option": 2,
        "structure_aware": True,
        "dp_mech": "no_dp",
        "clients": 10,
    },
    {
        "id": "5_Privacy_10",
        "name": "FedALA-SA + Privacy",
        "option": 2,
        "structure_aware": True,
        "dp_mech": "gaussian",
        "clients": 10,
    },
    {
        "id": "6_Baseline_20",
        "name": "Baseline (Vanilla FedALA)",
        "option": 0,
        "structure_aware": False,
        "dp_mech": "no_dp",
        "clients": 20,
    },
    {
        "id": "7_Opt1_Degree_20",
        "name": "FedALA-SA (Opt 1 - Degree)",
        "option": 1,
        "structure_aware": True,
        "dp_mech": "no_dp",
        "clients": 20,
    },
    {
        "id": "8_Opt3_Layers_20",
        "name": "FedALA-SA (Opt 3 - Layers)",
        "option": 3,
        "structure_aware": True,
        "dp_mech": "no_dp",
        "clients": 20,
    },
    {
        "id": "9_Innovation_20",
        "name": "FedALA-SA (Opt 2 - Proximal)",
        "option": 2,
        "structure_aware": True,
        "dp_mech": "no_dp",
        "clients": 20,
    },
    {
        "id": "10_Privacy_20",
        "name": "FedALA-SA + Privacy",
        "option": 2,
        "structure_aware": True,
        "dp_mech": "gaussian",
        "clients": 20,
    },
]
