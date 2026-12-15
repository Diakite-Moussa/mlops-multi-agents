"""Générateurs déterministes des scénarios S8 (nominal, corrompu, dégradé, biaisé)."""
import numpy as np
import pandas as pd

from engine.agents.training import ops as training_ops
from engine.contract import DatasetContract

SCENARIOS = ("S-nominal", "S-corrompu", "S-dégradé", "S-biaisé", "S-naturel")


def inject_scenario(
    df: pd.DataFrame,
    contract: DatasetContract,
    scenario: str,
    seed: int = 42,
    bias_flip_fraction: float = 0.40,
) -> pd.DataFrame:
    """Retourne une copie du dataset modifiée selon le scénario demandé."""
    if scenario in ("S-nominal", "S-naturel"):
        return df.copy()

    rng = np.random.default_rng(seed)
    out = df.copy()

    if scenario == "S-corrompu":
        numeric_cols = [
            c
            for c in out.columns
            if c not in {contract.target, *contract.id_columns}
            and pd.api.types.is_numeric_dtype(out[c])
            and not pd.api.types.is_bool_dtype(out[c])
        ]
        if not numeric_cols:
            raise ValueError("S-corrompu nécessite au moins une colonne numérique")

        col_main = numeric_cols[0]
        col_type = numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]

        # 1. 20 % de valeurs manquantes
        n_miss = max(1, int(0.20 * len(out)))
        miss_idx = rng.choice(out.index, size=n_miss, replace=False)
        out.loc[miss_idx, col_main] = np.nan

        # 2. Valeurs aberrantes (moyenne + 15 * écart-type)
        s_valid = out[col_main].dropna()
        std = float(s_valid.std()) if not s_valid.empty else 1.0
        mean = float(s_valid.mean()) if not s_valid.empty else 0.0
        n_out = max(3, int(0.02 * len(out)))
        out_idx = rng.choice(out.index, size=n_out, replace=False)
        out.loc[out_idx, col_main] = mean + 15.0 * (std if std > 0 else 1.0)

        # 3. Type cassé sur une feature numérique
        n_bad = max(3, int(0.01 * len(out)))
        bad_idx = rng.choice(out.index, size=n_bad, replace=False)
        out[col_type] = out[col_type].astype(object)
        out.loc[bad_idx, col_type] = "corrompu"

        # 4. Doublons (~5 %)
        n_dup = max(5, int(0.05 * len(out)))
        dup_rows = out.sample(n=min(n_dup, len(out)), random_state=seed)
        out = pd.concat([out, dup_rows], ignore_index=True)
        return out

    if scenario == "S-dégradé":
        # Permute la cible uniquement sur le jeu d'entraînement : test_df reste intact.
        train_df, _ = training_ops.split(out, contract, seed=training_ops.SEED)
        shuffled = rng.permutation(out.loc[train_df.index, contract.target].to_numpy())
        out.loc[train_df.index, contract.target] = shuffled
        return out

    if scenario == "S-biaisé":
        if contract.task != "classification" or not contract.sensitive_features:
            raise ValueError("S-biaisé nécessite une classification avec sensitive_features")
        sf = contract.sensitive_features[0]
        values = sorted(out[sf].dropna().astype(str).unique())
        if len(values) < 2:
            raise ValueError("S-biaisé nécessite au moins 2 groupes sensibles")
        target_group = "b" if "b" in values else values[1]
        mask = (out[sf].astype(str) == target_group) & (out[contract.target] == 1)
        pos_idx = out.index[mask]
        n_flip = max(1, int(bias_flip_fraction * len(pos_idx)))
        flip_idx = rng.choice(pos_idx, size=min(n_flip, len(pos_idx)), replace=False)
        out.loc[flip_idx, contract.target] = 0
        return out

    raise ValueError(f"scénario inconnu : {scenario!r}")
