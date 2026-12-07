import numpy as np
import pandas as pd


def engineer_seismic_features(df: pd.DataFrame):
    df_feat = df.copy()

    # 1. Domena wstrząsów sejsmicznych: energy vs maxenergy
    # Udział najsilniejszego wstrząsu w całkowitej energii wstrząsów [0, 1]
    df_feat['max_to_total_bump_energy'] = np.where(
        df_feat['energy'] > 0,
        df_feat['maxenergy'] / df_feat['energy'],
        0.0
    )

    # Średnia energia na jeden wstrząs
    df_feat['avg_bump_energy'] = np.where(
        df_feat['nbumps'] > 0,
        df_feat['energy'] / df_feat['nbumps'],
        0.0
    )

    # 2. Domena geofonu GMax: genergy vs gpuls
    # Średnia energia pojedynczego impulsu na GMax
    df_feat['gmax_energy_per_pulse'] = np.where(
        df_feat['gpuls'] > 0,
        df_feat['genergy'] / df_feat['gpuls'],
        0.0
    )

    # 3. Proporcja silniejszych wstrząsów (>= 10^3 J) do wszystkich wstrząsów
    high_energy_bumps = (
            df_feat['nbumps3'] + df_feat['nbumps4'] + df_feat['nbumps5'] +
            df_feat['nbumps6'] + df_feat['nbumps7'] + df_feat['nbumps89']
    )
    df_feat['high_energy_bump_ratio'] = np.where(
        df_feat['nbumps'] > 0,
        high_energy_bumps / df_feat['nbumps'],
        0.0
    )

    # 4. Flaga has_bumps
    df_feat['has_bumps'] = (df['nbumps'] > 0).astype(int)

    # 5. Flaga na moment w którym oba systemy podnoszą alarm
    levels = ['b','c','d']
    df_feat['both_methods_alert'] = (df_feat['seismic'].isin(levels) &
                                     df_feat['seismoacoustic'].isin(levels)).astype(int)

    return df_feat