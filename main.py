import datetime
from typing import Dict, List
import numpy as np
import pandas as pd
import json
from dataclasses import dataclass, asdict
from tqdm import tqdm

ADAPTACOES = {
    "leve_moderado_longo": [0,0,0,0,-5,-5,-10,-10,-5,-5,-10,-10,-5,-10,-5,-15],
    "intervalado": [0,0,0,0,-10,-10,-15,-15,-10,-10,-15,-15,-10,-15,-10,-20],
}

MIN_LEVEL = {
    5: 0,
    10: 0,
    15: 2,
    21: 2,
    42: 2,
}

TEMPO_MAX_LONGO = {
    42: 3.5 * 3600,
    21: 2.5 * 3600,
    15: None,
    10: None,
    5: None
}

PACE_TYPE = {
    "Rodagem Leve": "easy",
    "Corrida Moderada": "marathon",
    "Limiar": "threshold",
    "Longo": "marathon",
    "Fartlek": "fartlek"
}

DISTANCIAS = {
    "Rodagem Leve": {
        5: [[3,3,5,5,7],[3,4,6,6,8],[4,5,6,6,8],[4,5,7,7,9]],
        10: [[5,5,6,7,8],[5,6,6,7,8],[6,7,6,8,9],[6,7,7,8,9]],
        15: [[6,7,8],[6,7,8],[6,8,9],[7,8,9]],
        21: [[6,7,8],[6,7,8],[6,8,9],[7,8,9]],
        42: [[8,10,13],[9,11,14],[10,12,14],[10,12,14]],
    },
    "Corrida Moderada": {
        5: [[4,4,5,6,8],[4,4,5,6,8],[4,4,5,7,9],[5,5,6,7,9]],
        10: [[5,5,6,7,9],[6,6,7,7,9],[7,7,8,8,10],[7,7,8,8,10]],
        15: [[6,7,9],[7,7,9],[8,8,10],[8,8,10]],
        21: [[6,7,9],[7,7,9],[8,8,10],[8,8,10]],
        42: [[10,11,13],[10,11,14],[11,12,14],[11,12,14]],
    },
    "Limiar": {
        5: [[3,3,4,5,6],[3,4,4,5,6],[4,4,5,6,7],[4,4,5,6,7]],
        10: [[3,3,4,5,6],[3,4,4,5,6],[4,4,5,6,7],[4,4,5,6,7]],
        15: [[4,5,6],[4,5,6],[5,6,7],[5,6,7]],
        21: [[4,5,6],[4,5,6],[5,6,7],[5,6,7]],
        42: [[7,8,8],[7,8,8],[8,9,9],[8,9,10]],
    },
    "Longo": {
        5: [[4,4,6,8,10],[4,5,6,8,10],[4,5,7,9,12],[5,5,7,9,12]],
        10: [[4,5,8,10,10],[4,6,8,10,12],[5,6,9,12,14],[6,7,9,12,16]],
        15: [[8,10,12],[8,10,12],[9,11,12],[9,11,13],[10,12,13],[10,12,13],
             [11,13,13],[11,13,14],[12,14,14],[12,14,15],[13,15,15],
             [13,15,16],[14,16,17],[14,16,18],[12,14,16]],
        21: [[10,12,15],[10,12,15],[12,14,16],[12,14,16],
             [14,16,18],[14,16,18],[16,17,20],[16,17,20],
             [17,18,21],[17,18,21],[18,20,22],[18,20,22],
             [19,21,23],[19,22,23],[14,15,18]],
        42: [[20,20,20],[22,22,22],[22,22,24],[24,24,24],
             [24,24,26],[26,26,28],[26,28,28],[28,28,30],
             [28,30,30],[30,30,32],[30,32,34],[32,34,36],
             [28,30,36],[21,21,26],[15,15,18]]
    }
}

@dataclass
class SimpleRun:
    tipo: str
    distancia: float
    ritmo: list

@dataclass
class IntervalTraining:
    tipo: str
    repeticoes: int
    distancia_repeticao_km: float
    ritmo_repeticao: list
    tempo_pausa_min: float
    pausa: str = "passivo"

@dataclass
class FartlekTraining:
    tipo: str
    repeticoes: int
    tempo_forte: int
    ritmo_repeticao_forte: list
    tempo_fraco: int
    ritmo_repeticao_fraco: list


def load_tables():
    vdot_table = np.loadtxt('level_12_min_test.csv', skiprows=1, delimiter=',')
    paces_table = pd.read_csv('table_paces.csv')
    return vdot_table, paces_table

def round_timedelta(tdelta):
    total_sec = round(tdelta.total_seconds())
    return datetime.timedelta(seconds=total_sec)

def format_timedelta(tdelta):
    total_sec = int(tdelta.total_seconds())
    minutes, seconds = divmod(total_sec, 60)
    return f"{minutes}:{seconds:02d}"

def str_to_timedelta(pace_str):
    parts = list(map(int, pace_str.split(":")))
    if len(parts) == 3:
        horas, minutos, segundos = parts
        total_seconds = horas * 3600 + minutos * 60 + segundos
    elif len(parts) == 2:
        minutos, segundos = parts
        total_seconds = minutos * 60 + segundos
    else:
        total_seconds = int(parts[0]) * 60
    return datetime.timedelta(seconds=total_seconds)

def sum_percentage_pace(pace, percentage, intensity_factor=1.0):
    adj_percentage = percentage * intensity_factor
    total_seconds = pace.total_seconds()
    new_seconds = total_seconds + total_seconds * adj_percentage
    return datetime.timedelta(seconds=new_seconds)

def get_distancy_from_time(twelve_minute_test:str):
    ritmo_minutos = rhythm_from_minuts(twelve_minute_test)
    velocidade_km_por_minuto = 1 / ritmo_minutos
    distancia_km = velocidade_km_por_minuto * 12
    return np.round(distancia_km,1)

def rhythm_from_minuts(twelve_minute_test:str):
    parts = list(map(int, twelve_minute_test.split(':')))
    if len(parts) == 3:
        horas, minutos, segundos = parts
        total_min = horas * 60 + minutos + segundos/60
    elif len(parts) == 2:
        minutos, segundos = parts
        total_min = minutos + segundos/60
    else:
        total_min = float(parts[0])
    return total_min

def clamp_week_index(week, length):
    return max(0, min(week, length-1))

def map_week_to_original(current_week, total_weeks_remaining, cycle_weeks=16):
    fraction = current_week / max(1, total_weeks_remaining - 1)
    week_orig = int(fraction * (cycle_weeks - 1))
    week_orig = max(week_orig - 2, 0)
    return week_orig


def parse_pace_to_seconds(pace_str):
    parts = list(map(int, pace_str.split(":")))
    if len(parts) == 3:
        h, m, s = parts
        return h * 3600 + m * 60 + s
    elif len(parts) == 2:
        m, s = parts
        return m * 60 + s
    else:
        return int(parts[0]) * 60

def get_level_runner(twelve_minute_test:str, vdot_table):
    distancy = get_distancy_from_time(twelve_minute_test)
    pos = np.where(vdot_table[:,0]==distancy)
    vdot = vdot_table[pos[0]][0,1] if pos[0].size > 0 else 35
    if distancy < 1.8:
        return 0, vdot
    elif distancy <= 2.2:
        return 1, vdot
    elif distancy <= 2.7:
        return 2, vdot
    elif distancy <= 3.2:
        return 3, vdot
    else:
        return 4, vdot

def find_paces(vdot, paces_table):
    row = paces_table[ paces_table['Vdot']==int(vdot) ]
    return {
        'easy': str_to_timedelta(row['EASY/LONG PACE'].values[0]),
        'marathon': str_to_timedelta(row['MARATHON PACE'].values[0]),
        'threshold': str_to_timedelta(row['THRESHOLD PACE 400m km'].values[0]),
        'repetition': str_to_timedelta(row['REPETITION PACE km'].values[0]),
        'interval': str_to_timedelta(row['INTERVAL PACE 400m km'].values[0]),
        'fartlek': str_to_timedelta(row['INTERVAL PACE 400m 1.2km'].values[0])
    }

def adapt_train(training_goal, remaining_weeks):
    goals = [5,10,15,21,42]
    if training_goal != 5:
        idx = np.where(np.asarray(goals)==training_goal)[0][0] - 1
        training_goal = goals[idx]
        remaining_weeks = 14 - (remaining_weeks - 16)
    else:
        remaining_weeks = remaining_weeks - 16 - 1
    return training_goal, remaining_weeks

def limitar_longo_por_tempo(distancia_km, ritmo_td, nivel, tempo_max_segundos):
    tempo_total_seg = distancia_km * ritmo_td.total_seconds()
    if tempo_max_segundos and tempo_total_seg > tempo_max_segundos:
        distancia_km = tempo_max_segundos / ritmo_td.total_seconds()
    return round(distancia_km, 1)

def generate_simple_run(train_type, week, level, adapt, base_pace, distances_table,
                        tempo_max=None, volume_factor=1.0, intensity_factor=1.0,
                        total_weeks_remaining=16):
    week_mapped = map_week_to_original(week, total_weeks_remaining)
    week_idx = clamp_week_index(week_mapped // 4, len(distances_table))
    level_idx = clamp_week_index(level, len(distances_table[week_idx]))
    distance = distances_table[week_idx][level_idx]

    distance *= volume_factor
    adj = adapt[clamp_week_index(week_mapped-1, len(adapt))]

    pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.03, intensity_factor) +
                               datetime.timedelta(seconds=adj))
    pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.03, intensity_factor) +
                               datetime.timedelta(seconds=adj))

    if train_type == "Longo" and tempo_max is not None:
        distance = limitar_longo_por_tempo(distance, base_pace, level, tempo_max)

    return SimpleRun(
        tipo=train_type,
        distancia=round(distance, 1),
        ritmo=[format_timedelta(pace_min), format_timedelta(pace_max)]
    )


def compute_adjustment_factor_detailed_weighted(proposed_weeks, performed_weeks, weights=None):
    """
    Calcula fatores médios de ajuste (volume e ritmo) separadamente por tipo de treino,
    com ponderação opcional de importância.

    Args:
        proposed_weeks: list of weeks, each week is a list of dicts (treinos previstos)
        performed_weeks: list of weeks, each week is a list of dicts (treinos realizados)
        weights: dict opcional, ex:
            {
                "Longo": 2.0,
                "Intervalado": 1.5,
                "Limiar": 1.2,
                "Rodagem Leve": 1.0,
                "Fartlek": 1.0
            }

    Returns:
        dict com factors para cada tipo de treino:
        {
            "Longo": {
                "factor_volume": ...,
                "factor_pace": ...
            },
            ...
        }
    """
    if weights is None:
        weights = {
            "Longo": 2.0,
            "Intervalado": 1.5,
            "Limiar": 1.2,
            "Rodagem Leve": 1.0,
            "Corrida Moderada": 1.0,
            "Fartlek": 1.0
        }

    # Acumular valores
    sums = {}
    for prop_week, perf_week in zip(proposed_weeks, performed_weeks):
        for prop_t, perf_t in zip(prop_week, perf_week):
            tipo = prop_t.get("tipo")
            if tipo is None:
                continue

            # Volume
            prop_vol = prop_t.get("distancia", prop_t.get("total_volume_km", 0))
            perf_vol = perf_t.get("distancia", perf_t.get("total_volume_km", 0))
            if prop_vol and prop_vol > 0:
                ratio_vol = perf_vol / prop_vol
                sums.setdefault(tipo, {}).setdefault("volumes", []).append(ratio_vol)

            # Ritmo médio (em segundos)
            prop_paces = prop_t.get("ritmo")
            perf_paces = perf_t.get("ritmo")
            if prop_paces and perf_paces:
                try:
                    prop_pace_avg = np.mean([parse_pace_to_seconds(p) for p in prop_paces])
                    perf_pace_avg = np.mean([parse_pace_to_seconds(p) for p in perf_paces])
                    ratio_pace = perf_pace_avg / prop_pace_avg
                    sums.setdefault(tipo, {}).setdefault("paces", []).append(ratio_pace)
                except:
                    pass

    # Calcular médias ponderadas
    factors = {}
    for tipo, data in sums.items():
        vol_list = data.get("volumes", [])
        pace_list = data.get("paces", [])

        factor_vol = np.average(vol_list, weights=[weights[tipo]] * len(vol_list)) if vol_list else 1.0
        factor_pace = np.average(pace_list, weights=[weights[tipo]] * len(pace_list)) if pace_list else 1.0

        factors[tipo] = {
            "factor_volume": float(factor_vol),
            "factor_pace": float(factor_pace)
        }

    return factors

def adjust_pace(base_pace, factor):
    """
    Retorna um timedelta ajustado multiplicando o pace original pelo fator desejado.
    """
    new_seconds = base_pace.total_seconds() * factor
    return datetime.timedelta(seconds=new_seconds)

def train_fartlek(week, level, adapt, paces, goal, volume_factor=1.0, intensity_factor=1.0):
    threshold_pace = paces["threshold"]
    forte_pace_min = round_timedelta(sum_percentage_pace(threshold_pace, -0.03, intensity_factor))
    forte_pace_max = round_timedelta(sum_percentage_pace(threshold_pace, 0.03, intensity_factor))

    easy_pace = paces["easy"]
    fraco_pace_min = round_timedelta(sum_percentage_pace(easy_pace, +0.03, intensity_factor))
    fraco_pace_max = round_timedelta(sum_percentage_pace(easy_pace, +0.03, intensity_factor))

    training_5k = {
        0:[3,2,4], 2:[3,3,3], 4:[3,4,3], 6:[4,3,3],
        8:[4,4,2], 10:[3,4,3], 12:[4,4,2], 14:[4,5,2]
    }
    training_10k = {
        0:[3,2,4], 2:[3,4,3], 4:[3,4,4], 6:[4,5,3],
        8:[4,4,4], 10:[6,3,4], 12:[5,4,4], 14:[5,5,3]
    }

    training = training_10k if goal == 10 else training_5k
    reps, tempo_forte, tempo_fraco = training.get(week, [3, 3, 3])
    reps = int(reps * volume_factor)

    return FartlekTraining(
        tipo="Fartlek",
        repeticoes=reps,
        tempo_forte=int(tempo_forte * volume_factor),
        ritmo_repeticao_forte=[format_timedelta(forte_pace_min), format_timedelta(forte_pace_max)],
        tempo_fraco=int(tempo_fraco * volume_factor),
        ritmo_repeticao_fraco=[format_timedelta(fraco_pace_min), format_timedelta(fraco_pace_max)]
    )

def train_intervalado_marathon(week, level, adapt, paces, volume_factor=1.0, intensity_factor=1.0):
    level = max(0, level - 2)

    distance = [1,1,2,2,1.5,1.5,3,3,2,2,4,4,3,3]
    rest = [2,2,3,3,2,2,3,3,3,3,4,4,5,5]
    repetitions = [8,8,4,4,6,6,3,3,4,4,2,2,3,3]

    d = distance[week] * volume_factor
    r = rest[week]
    reps = int(repetitions[week] * volume_factor)

    base_pace = paces["threshold"] if d >= 3 else paces["interval"]

    if d >= 3:
        pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.02, intensity_factor))
        pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.02, intensity_factor))
    else:
        pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.03, intensity_factor))
        pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.03, intensity_factor))

    pace_min -= datetime.timedelta(seconds=adapt[week - 1])
    pace_max -= datetime.timedelta(seconds=adapt[week - 1])

    return IntervalTraining(
        tipo="Intervalado",
        repeticoes=reps,
        distancia_repeticao_km=round(d, 2),
        ritmo_repeticao=[format_timedelta(pace_min), format_timedelta(pace_max)],
        tempo_pausa_min=r
    )

def train_intervalado_half(week, level, adapt, paces, volume_factor=1.0, intensity_factor=1.0):
    """
    Gera treino intervalado para meia maratona (21 km), ajustado por volume e intensidade.
    """
    level = max(0, level - 2)  # Reduz levemente o nível para os intervalos ficarem mais seguros

    # Dados por semana: distância da repetição (km), tempo de pausa (min), repetições
    distance = [1, 1, 2, 2, 1.5, 1.5, 2, 2, 3, 3, 3, 3, 4, 4]
    rest = [2, 2, 3, 3, 2, 2, 3, 3, 3, 3, 3, 3, 5, 5]
    repetitions = [6, 6, 3, 3, 5, 5, 3, 3, 2, 2, 2, 2, 2, 2]

    # Evita índices fora da lista
    week = clamp_week_index(week, len(distance))

    d = distance[week] * volume_factor
    r = rest[week]
    reps = max(1, int(repetitions[week] * volume_factor))

    base_pace = paces["threshold"] if d >= 3 else paces["interval"]

    if d >= 3:
        pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.02, intensity_factor))
        pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.02, intensity_factor))
    else:
        pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.03, intensity_factor))
        pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.03, intensity_factor))

    pace_min -= datetime.timedelta(seconds=adapt[max(0, week - 1)])
    pace_max -= datetime.timedelta(seconds=adapt[max(0, week - 1)])

    return IntervalTraining(
        tipo="Intervalado",
        repeticoes=reps,
        distancia_repeticao_km=round(d, 2),
        ritmo_repeticao=[format_timedelta(pace_min), format_timedelta(pace_max)],
        tempo_pausa_min=r
    )


def train_intervalado_5k_10k(week, level, adapt, paces, goal, volume_factor=1.0, intensity_factor=1.0):
    if level <= 1:
        training = {
            0:[6,300,"1:30"], 1:[6,400,"1:45"], 2:[8,300,"1:30"], 3:[8,400,"1:45"],
            4:[8,300,"1:30"], 5:[8,400,"1:45"], 6:[10,300,"1:30"], 7:[10,400,"1:45"],
            8:[10,300,"1:15"], 9:[10,400,"1:30"], 10:[8,600,"1:30"], 11:[10,400,"1:30"],
            12:[10,400,"1:15"], 13:[12,400,"1:30"], 14:[10,300,"1:00"]
        }
    elif level <= 3:
        training = {
            0:[8,300,"1:30"], 1:[8,400,"1:45"], 2:[10,400,"1:30"], 3:[8,600,"1:45"],
            4:[10,300,"1:30"], 5:[10,400,"1:45"], 6:[12,300,"1:30"], 7:[10,600,"1:45"],
            8:[10,400,"1:15"], 9:[12,400,"1:30"], 10:[10,600,"1:30"], 11:[12,400,"1:30"],
            12:[12,400,"1:15"], 13:[10,600,"1:30"], 14:[12,400,"1:00"]
        }
    else:
        training = {
            0:[10,300,"1:15"], 1:[10,400,"1:30"], 2:[12,400,"1:15"], 3:[10,600,"1:30"],
            4:[12,300,"1:15"], 5:[12,400,"1:00"], 6:[14,300,"0:45"], 7:[12,600,"1:15"],
            8:[12,400,"1:00"], 9:[14,400,"1:15"], 10:[12,600,"1:15"], 11:[14,400,"1:00"],
            12:[14,400,"1:15"], 13:[12,600,"1:15"], 14:[14,400,"0:45"]
        }

    reps, dist_m, pausa_str = training.get(week, [8, 400, "1:30"])
    reps = int(reps * volume_factor)
    dist_km = (dist_m / 1000) * volume_factor

    base_pace = paces["repetition"]

    if dist_km >= 0.6:
        pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.02, intensity_factor))
        pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.02, intensity_factor))
    else:
        pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.03, intensity_factor))
        pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.03, intensity_factor))

    pace_min += datetime.timedelta(seconds=adapt[week - 1])
    pace_max += datetime.timedelta(seconds=adapt[week - 1])

    pausa_min = int(pausa_str.split(":")[0]) + int(pausa_str.split(":")[1]) / 60

    return IntervalTraining(
        tipo="Intervalado",
        repeticoes=reps,
        distancia_repeticao_km=round(dist_km, 2),
        ritmo_repeticao=[format_timedelta(pace_min), format_timedelta(pace_max)],
        tempo_pausa_min=pausa_min
    )

def train_intervalado_15k(week, level, adapt, paces, volume_factor=1.0, intensity_factor=1.0):
    """
    Gera treino intervalado para prova de 15 km, ajustado por volume e intensidade.
    """
    level = max(0, level - 2)  # Reduz levemente o nível para segurança

    # Tabela específica para 15k, baseada em repetições, distância (m) e pausa
    training = {
        1: [8, 400, "1:30"],
        2: [8, 600, "1:45"],
        3: [10, 400, "1:30"],
        4: [8, 600, "1:45"],
        5: [10, 400, "1:30"],
        6: [10, 600, "1:45"],
        7: [12, 400, "1:30"],
        8: [10, 600, "1:45"],
        9: [10, 600, "1:15"],
        10: [12, 600, "1:30"],
        11: [10, 600, "1:30"],
        12: [12, 600, "1:30"],
        13: [12, 600, "1:15"],
        14: [10, 800, "1:30"],
        15: [12, 600, "1:00"],
    }

    # Limita semana ao máximo previsto
    week = clamp_week_index(week + 1, max(training.keys()))

    reps, dist_m, pausa_str = training.get(week, [8, 400, "1:30"])
    reps = max(1, int(reps * volume_factor))
    dist_km = (dist_m / 1000.0) * volume_factor

    base_pace = paces["repetition"]

    # Ajuste de pace para intensidade
    pace_min = round_timedelta(sum_percentage_pace(base_pace, -0.03, intensity_factor))
    pace_max = round_timedelta(sum_percentage_pace(base_pace, +0.03, intensity_factor))

    pace_min += datetime.timedelta(seconds=adapt[max(0, week - 1)])
    pace_max += datetime.timedelta(seconds=adapt[max(0, week - 1)])

    pausa_min = int(pausa_str.split(":")[0]) + int(pausa_str.split(":")[1]) / 60

    return IntervalTraining(
        tipo="Intervalado",
        repeticoes=reps,
        distancia_repeticao_km=round(dist_km, 2),
        ritmo_repeticao=[format_timedelta(pace_min), format_timedelta(pace_max)],
        tempo_pausa_min=pausa_min
    )

def workout(number_of_workouts:int,
            remaining_weeks:int,
            twelve_minute_test:str,
            training_goal:int,
            vdot_table,
            paces_table,
            proposed_weeks=None,
            performed_weeks=None):

    adjustment_factors = compute_adjustment_factor_detailed_weighted(
        proposed_weeks or [],
        performed_weeks or []
    )

    level_runner, vdot = get_level_runner(twelve_minute_test, vdot_table)

    if level_runner < MIN_LEVEL[training_goal]:
        return json.dumps({
            "erro": f"Nível {level_runner} insuficiente para realizar a prova de {training_goal} km."
        })

    paces = find_paces(vdot, paces_table)
    adapt = ADAPTACOES["leve_moderado_longo"]

    if remaining_weeks > 16:
        training_goal, current_week = adapt_train(training_goal, remaining_weeks)
    else:
        current_week = 16 - remaining_weeks

    treino_plan = []

    treino_dias = {
        3: ["Intervalado", "Limiar", "Longo"],
        4: ["Intervalado", "Corrida Moderada", "Limiar", "Longo"],
        5: ["Intervalado", "Rodagem Leve", "Limiar", "Corrida Moderada", "Longo"],
        6: ["Intervalado", "Corrida Moderada", "Limiar", "Rodagem Leve", "Longo", "Rodagem Leve"]
    }

    if training_goal in [5, 10]:
        if current_week == 15:
            dias_semana = ["Limiar", "Corrida Moderada", "Rodagem Leve", "Dia da Prova!"]
        else:
            dias_semana = treino_dias.get(number_of_workouts, [])
    else:
        if current_week == 14:
            dias_semana = ["Rodagem Leve", "Corrida Moderada", "Rodagem Leve", "Longo"]
        elif current_week == 15:
            dias_semana = ["Rodagem Leve", "Corrida Moderada", "Rodagem Leve", "Dia da Prova!"]
        else:
            dias_semana = treino_dias.get(number_of_workouts, [])

    if current_week < 14:
        if current_week % 2 == 0:
            dias_semana = ["Fartlek" if d == "Limiar" else d for d in dias_semana]

    for t in dias_semana:
        factor_vol = adjustment_factors.get(t, {}).get("factor_volume", 1.0)
        factor_pace = adjustment_factors.get(t, {}).get("factor_pace", 1.0)

        if t in ["Rodagem Leve", "Corrida Moderada", "Limiar", "Longo"]:
            distances = DISTANCIAS[t][training_goal]
            pace_type = PACE_TYPE[t]

            adjusted_pace = adjust_pace(paces[pace_type], factor_pace)

            if t == "Longo":
                treino = generate_simple_run(
                    t, current_week, level_runner, adapt,
                    adjusted_pace, distances,
                    tempo_max=TEMPO_MAX_LONGO.get(training_goal),
                    volume_factor=factor_vol,
                    intensity_factor=factor_pace,
                    total_weeks_remaining=remaining_weeks
                )
            else:
                treino = generate_simple_run(
                    t, current_week, level_runner, adapt,
                    adjusted_pace, distances,
                    volume_factor=factor_vol,
                    intensity_factor=factor_pace,
                    total_weeks_remaining=remaining_weeks
                )
        elif t == "Intervalado":
            paces_adj = paces.copy()
            for key in ["interval", "threshold", "repetition"]:
                paces_adj[key] = adjust_pace(paces[key], factor_pace)

            if training_goal == 42:
                treino = train_intervalado_marathon(current_week, level_runner, adapt, paces_adj,
                                                    volume_factor=factor_vol, intensity_factor=factor_pace)
            elif training_goal == 21:
                treino = train_intervalado_half(current_week, level_runner, adapt, paces_adj,
                                                volume_factor=factor_vol, intensity_factor=factor_pace)
            elif training_goal == 15:
                treino = train_intervalado_15k(current_week, level_runner, adapt, paces_adj,
                                               volume_factor=factor_vol, intensity_factor=factor_pace)
            elif training_goal in [5, 10]:
                treino = train_intervalado_5k_10k(current_week, level_runner, adapt, paces_adj,
                                                  training_goal,
                                                  volume_factor=factor_vol, intensity_factor=factor_pace)
            else:
                treino = SimpleRun(t, 0, [])
        elif t == "Fartlek":
            paces_adj = paces.copy()
            for key in ["threshold", "easy", "marathon"]:
                paces_adj[key] = adjust_pace(paces[key], factor_pace)

            treino = train_fartlek(current_week, level_runner, adapt, paces_adj,
                                   training_goal,
                                   volume_factor=factor_vol, intensity_factor=factor_pace)
        elif t == "Dia da Prova!":
            treino = SimpleRun(tipo="Dia da Prova!", distancia=training_goal, ritmo=[])
        else:
            treino = SimpleRun(t, 0, [])

        treino_plan.append(asdict(treino))

    output = {
        "atleta": {
            "nivel": int(level_runner),
            "vdot": float(vdot),
            "prova": f"{training_goal} km",
            "semanas_restantes": int(remaining_weeks),
            "semana_ciclo": int(current_week)
        },
        "treino": treino_plan
    }

    return json.dumps(output, indent=2)

import os
import numpy as np
import pandas as pd

def load_tables():
    base_dir = os.path.dirname(__file__) 
    vdot_path = os.path.join(base_dir, 'level_12_min_test.csv')
    paces_path = os.path.join(base_dir, 'table_paces.csv')
    
    vdot_table = np.loadtxt(vdot_path, delimiter=',', skiprows=1)
    paces_table = pd.read_csv(paces_path)
    
    return vdot_table, paces_table


vdot_table, paces_table = load_tables()

def generate_test_cases():
    twelve_tests = [
        "7:30", "6:30", "6:00", "5:30", "5:00", "4:30", "4:00", "3:30"
    ]
    goals = [5, 10, 15, 21, 42]
    workouts_per_week = [3, 4, 5, 6]

    test_cases = []
    case_id = 0
    for test_time in twelve_tests:
        for goal in goals:
            for workouts in workouts_per_week:
                case_id += 1
                test_cases.append({
                    "id": case_id,
                    "twelve_minute_test": test_time,
                    "training_goal": goal,
                    "number_of_workouts": workouts,
                    "description": f"{test_time} → {goal}km, {workouts} treinos/sem"
                })
    return test_cases

def save_report_as_md(case: dict, weeks_data: List[Dict], output_dir: str = "relatorios"):
    os.makedirs(output_dir, exist_ok=True)

    case_id = case["id"]
    desc = case["description"].replace(" ", "_").replace("/", "-")
    md_filename = f"{output_dir}/caso_{case_id:03d}_{desc}.md"

    md_content = f"# Plano de Treino - Caso {case_id}\n\n"
    md_content += f"**Teste 12 min:** {case['twelve_minute_test']}  \n"
    md_content += f"**Meta:** {case['training_goal']} km  \n"
    md_content += f"**Treinos/semana:** {case['number_of_workouts']}  \n"
    md_content += f"**Gerado em:** {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}  \n\n"
    md_content += "---\n\n"

    for week_data in weeks_data:
        semana = week_data["semana"]
        remaining = week_data["remaining_weeks"]
        atleta = week_data["atleta"]
        treinos = week_data["treinos"]

        md_content += f"## Semana {semana} (restam {remaining} semanas)\n\n"
        md_content += f"- **Nível:** {atleta['nivel']} | **VDOT:** {atleta['vdot']:.1f} | **Prova:** {atleta['prova']}\n\n"
        md_content += "| Tipo | Detalhes |\n"
        md_content += "|------|----------|\n"

        for t in treinos:
            tipo = t.get("tipo", "Desconhecido")
            row = f"| **{tipo}** | "

            if tipo == "Dia da Prova!":
                row += f"**{t.get('distancia', '?')} km** |"
            elif tipo in ["Rodagem Leve", "Corrida Moderada", "Limiar", "Longo"]:
                dist = t.get("distancia", "?")
                ritmo = t.get("ritmo", [])
                r_str = f" `{ritmo[0]}-{ritmo[1]}`" if len(ritmo) == 2 else ""
                row += f"{dist} km{r_str} |"
            elif tipo == "Intervalado":
                reps = t.get("repeticoes", "?")
                dist = t.get("distancia_repeticao_km", "?")
                ritmo = t.get("ritmo_repeticao", [])
                pausa = t.get("tempo_pausa_min", "?")
                r_str = f" `{ritmo[0]}-{ritmo[1]}`" if len(ritmo) == 2 else ""
                row += f"{reps}× {dist}km{r_str}, pausa {pausa}min |"
            elif tipo == "Fartlek":
                reps = t.get("repeticoes", "?")
                forte = t.get("tempo_forte", "?")
                fraco = t.get("tempo_fraco", "?")
                rf = t.get("ritmo_repeticao_forte", [])
                rw = t.get("ritmo_repeticao_fraco", [])
                rf_str = f"`{rf[0]}-{rf[1]}`" if len(rf) == 2 else "?"
                rw_str = f"`{rw[0]}-{rw[1]}`" if len(rw) == 2 else "?"
                row += f"{reps}× ({forte}s {rf_str} / {fraco}s {rw_str}) |"
            else:
                row += "detalhes não disponíveis |"

            md_content += row + "\n"
        md_content += "\n---\n\n"

    with open(md_filename, "w", encoding="utf-8") as f:
        f.write(md_content)


    return md_filename

def generate_master_report(all_cases, all_weeks_data, output_dir="relatorios"):
    master_md = f"# RELATÓRIO GERAL DE PLANOS DE TREINO\n\n"
    master_md += f"**Gerado em:** {datetime.datetime.now().strftime('%d/%m/%Y %H:%M')}  \n"
    master_md += f"**Total de Casos Analisados:** {len(all_cases)}  \n\n"
    master_md += "---\n\n"

    master_md += "## Índice de Casos\n\n"
    for case in all_cases:
        case_id = case["id"]
        desc = case["description"]
        master_md += f"- [{case_id:03d} - {desc}](#caso-{case_id:03d})\n"
    master_md += "\n---\n\n"

    master_md += "## Estatísticas Gerais\n\n"

    goals_count = {}
    workouts_count = {}
    levels_count = {}
    for case in all_cases:
        goal = case["training_goal"]
        workouts = case["number_of_workouts"]
        twelve = case["twelve_minute_test"]
        level, vdot = get_level_runner(twelve, vdot_table)

        goals_count[goal] = goals_count.get(goal, 0) + 1
        workouts_count[workouts] = workouts_count.get(workouts, 0) + 1
        levels_count[level] = levels_count.get(level, 0) + 1

    master_md += "### Distribuição por Meta\n\n"
    master_md += "| Meta | Quantidade |\n|------|------------|\n"
    for g in sorted(goals_count.keys()):
        master_md += f"| {g} km | {goals_count[g]} |\n"
    master_md += "\n"

    master_md += "### Treinos por Semana\n\n"
    master_md += "| Treinos/Semana | Quantidade |\n|---------------|------------|\n"
    for w in sorted(workouts_count.keys()):
        master_md += f"| {w} | {workouts_count[w]} |\n"
    master_md += "\n"

    master_md += "### Níveis de Atletas\n\n"
    master_md += "| Nível | Quantidade | Faixa de Distância (12min) |\n"
    master_md += "|-------|------------|----------------------------|\n"
    level_ranges = {
        0: "< 1.8 km",
        1: "1.8 – 2.2 km",
        2: "2.2 – 2.7 km",
        3: "2.7 – 3.2 km",
        4: "> 3.2 km"
    }
    for lvl in sorted(levels_count.keys()):
        master_md += f"| {lvl} | {levels_count[lvl]} | {level_ranges.get(lvl, 'N/A')} |\n"
    master_md += "\n---\n\n"

    master_md += "## Detalhes por Caso\n\n"

    for case, weeks_data in zip(all_cases, all_weeks_data):
        if not weeks_data:
            continue  

        case_id = case["id"]
        twelve = case["twelve_minute_test"]
        goal = case["training_goal"]
        workouts = case["number_of_workouts"]

        level, vdot = get_level_runner(twelve, vdot_table)
        if level < MIN_LEVEL.get(goal, 0):
            master_md += f"### Caso {case_id:03d} - *Nível Insuficiente*\n\n"
            master_md += f"- **Teste 12 min:** `{twelve}` → Nível {level} | VDOT ~{vdot:.1f}\n"
            master_md += f"- **Meta:** {goal} km → **NÃO RECOMENDADO**\n\n"
            master_md += "---\n\n"
            continue

        master_md += f"### Caso {case_id:03d} - {twelve} → {goal}km, {workouts} treinos/semana\n\n"
        master_md += f"**Nível:** {level} | **VDOT:** {vdot:.1f} | **Semanas:** 16\n\n"

        master_md += "#### Evolução Semanal (Volume Total Estimado)\n\n"
        master_md += "| Semana | Volume Aprox. (km) | Longo Máx. |\n"
        master_md += "|--------|---------------------|------------|\n"

        total_volumes = []
        for week_data in weeks_data:
            semana = week_data["semana"]
            treinos = week_data["treinos"]
            volume_semana = 0
            longo_max = 0
            for t in treinos:
                if t["tipo"] in ["Rodagem Leve", "Corrida Moderada", "Limiar", "Longo"]:
                    volume_semana += t.get("distancia", 0)
                elif t["tipo"] == "Intervalado":
                    volume_semana += t.get("repeticoes", 0) * t.get("distancia_repeticao_km", 0)
                elif t["tipo"] == "Fartlek":
                    forte = t.get("tempo_forte", 0) / 60  # min
                    fraco = t.get("tempo_fraco", 0) / 60
                    reps = t.get("repeticoes", 0)
                    avg_pace_sec = (paces_table[paces_table['Vdot'] == int(vdot)]['THRESHOLD PACE 400m km'].apply(parse_pace_to_seconds).values[0])
                    dist_forte = (forte * 60) / avg_pace_sec if avg_pace_sec > 0 else 0
                    dist_fraco = (fraco * 60) / (avg_pace_sec * 1.3)
                    volume_semana += reps * (dist_forte + dist_fraco)
                elif t["tipo"] == "Longo":
                    longo_max = max(longo_max, t.get("distancia", 0))

            total_volumes.append(volume_semana)
            master_md += f"| {semana} | {volume_semana:.1f} km | {longo_max:.1f} km |\n"

        pico = max(total_volumes) if total_volumes else 0
        master_md += f"\n**Pico de Volume:** {pico:.1f} km (semana {total_volumes.index(pico) + 1})\n\n"

        master_md += "#### Exemplo: Semana 8 e Semana da Prova\n\n"
        exemplo1 = next((w for w in weeks_data if w["semana"] == 8), None)
        exemplo2 = next((w for w in weeks_data if "Dia da Prova!" in [t["tipo"] for t in w["treinos"]]), None)

        if exemplo1:
            master_md += "**Semana 8:**\n"
            for t in exemplo1["treinos"]:
                master_md += f"- {format_treino_curto(t)}\n"
            master_md += "\n"

        if exemplo2:
            master_md += "**Semana da Prova:**\n"
            for t in exemplo2["treinos"]:
                master_md += f"- {format_treino_curto(t)}\n"
            master_md += "\n"

        master_md += "---\n\n"

    master_path = os.path.join(output_dir, "RELATORIO_GERAL.md")
    with open(master_path, "w", encoding="utf-8") as f:
        f.write(master_md)

    print(f"\nRELATÓRIO MESTRE GERADO: {master_path}")
    return master_path


def format_treino_curto(t):
    tipo = t.get("tipo", "")
    if tipo == "Dia da Prova!":
        return f"**{tipo}:** {t.get('distancia')} km"
    elif tipo in ["Rodagem Leve", "Corrida Moderada", "Limiar", "Longo"]:
        d = t.get("distancia", "?")
        r = t.get("ritmo", [])
        ritmo_str = f" `{r[0]}-{r[1]}`" if len(r) == 2 else ""
        return f"**{tipo}:** {d} km{ritmo_str}"
    elif tipo == "Intervalado":
        reps = t.get("repeticoes")
        dist = t.get("distancia_repeticao_km")
        r = t.get("ritmo_repeticao", [])
        pausa = t.get("tempo_pausa_min")
        ritmo_str = f" `{r[0]}-{r[1]}`" if len(r) == 2 else ""
        return f"**Intervalado:** {reps}×{dist}km{ritmo_str}, {pausa}min pausa"
    elif tipo == "Fartlek":
        reps = t.get("repeticoes")
        forte = t.get("tempo_forte")
        fraco = t.get("tempo_fraco")
        rf = t.get("ritmo_repeticao_forte", [])
        rw = t.get("ritmo_repeticao_fraco", [])
        rf_str = f"`{rf[0]}-{rf[1]}`" if len(rf) == 2 else "?"
        rw_str = f"`{rw[0]}-{rw[1]}`" if len(rw) == 2 else "?"
        return f"**Fartlek:** {reps}×({forte}s {rf_str}/{fraco}s {rw_str})"
    return f"**{tipo}**"

def save_all_cases_to_json(all_cases, all_weeks_data, output_dir="relatorios", filename="todos_os_casos.json"):
    """
    Salva todos os casos de teste e seus planos completos em um único JSON.
    
    Args:
        all_cases: Lista de dicionários com metadados dos casos
        all_weeks_data: Lista de listas com dados de cada semana (16 por caso válido)
        output_dir: Diretório de saída
        filename: Nome do arquivo JSON
    
    Returns:
        Caminho do arquivo JSON gerado
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)

    full_data = {
        "gerado_em": datetime.datetime.now().isoformat(),
        "total_casos": len(all_cases),
        "casos": []
    }

    case_idx = 0
    week_data_idx = 0

    for case in all_cases:
        case_id = case["id"]
        twelve = case["twelve_minute_test"]
        goal = case["training_goal"]
        workouts = case["number_of_workouts"]

        level, vdot = get_level_runner(twelve, vdot_table)
        min_level = MIN_LEVEL.get(goal, 0)

        caso_data = {
            "id": case_id,
            "descricao": case["description"],
            "teste_12_min": twelve,
            "meta_km": goal,
            "treinos_por_semana": workouts,
            "nivel_atleta": int(level),
            "vdot": float(vdot),
            "viavel": level >= min_level,
            "motivo_inviavel": f"Nível {level} < {min_level} necessário" if level < min_level else None,
            "semanas": []
        }

        if level >= min_level and week_data_idx < len(all_weeks_data):
            semanas = all_weeks_data[week_data_idx]
            for week in semanas:
                semana_data = {
                    "semana_numero": week["semana"],
                    "semanas_restantes": week["remaining_weeks"],
                    "atleta": week["atleta"],
                    "treinos": week["treinos"]
                }
                caso_data["semanas"].append(semana_data)
            week_data_idx += 1
        else:
            caso_data["semanas"] = []

        full_data["casos"].append(caso_data)
        case_idx += 1

    # Salvar JSON com indentação
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(full_data, f, indent=2, ensure_ascii=False)

    print(f"JSON com todos os casos salvo em: {output_path}")
    return output_path

def run_all_tests_with_reports():
    all_cases = generate_test_cases()
    total_cases = len(all_cases)
    all_weeks_data = []

    print(f"\n{'='*70}")
    print(f" INICIANDO {total_cases} CASOS COM RELATÓRIOS MD + PDF ")
    print(f"{'='*70}\n")

    for idx, case in enumerate(tqdm(all_cases, desc="Casos", unit="caso"), 1):
        print(f"\n{'-'*60}")
        print(f" CASO {idx}/{total_cases}: {case['description']}")
        print(f"{'-'*60}")

        twelve = case["twelve_minute_test"]
        goal = case["training_goal"]
        workouts = case["number_of_workouts"]

        level, vdot = get_level_runner(twelve, vdot_table)
        if level < MIN_LEVEL.get(goal, 0):
            print(f"   Nível {level} insuficiente para {goal}km. Pulando...")
            continue

        weeks_data = []
        week_num = 1

        for remaining in range(16, 0, -1):
            try:
                output_json = workout(
                    number_of_workouts=workouts,
                    remaining_weeks=remaining,
                    twelve_minute_test=twelve,
                    training_goal=goal,
                    vdot_table=vdot_table,
                    paces_table=paces_table
                )
                output = json.loads(output_json)

                atleta = output["atleta"]
                print(f"   Semana {week_num} | Nível {atleta['nivel']} | VDOT {atleta['vdot']:.1f}")

                treinos_formatados = []
                for t in output["treino"]:
                    tipo = t.get("tipo")
                    if tipo == "Dia da Prova!":
                        treinos_formatados.append(t)
                        print(f"     → {tipo} {t.get('distancia', '?')} km")
                    elif tipo in ["Rodagem Leve", "Corrida Moderada", "Limiar", "Longo"]:
                        dist = t.get("distancia", "?")
                        ritmo = t.get("ritmo", [])
                        r_str = f" [{ritmo[0]}-{ritmo[1]}]" if len(ritmo) == 2 else ""
                        print(f"     → {tipo}: {dist} km{r_str}")
                        treinos_formatados.append(t)
                    elif tipo == "Intervalado":
                        reps = t.get("repeticoes", "?")
                        dist = t.get("distancia_repeticao_km", "?")
                        ritmo = t.get("ritmo_repeticao", [])
                        pausa = t.get("tempo_pausa_min", "?")
                        r_str = f" [{ritmo[0]}-{ritmo[1]}]" if len(ritmo) == 2 else ""
                        print(f"     → Intervalado: {reps}x {dist}km{r_str}, pausa {pausa}min")
                        treinos_formatados.append(t)
                    elif tipo == "Fartlek":
                        reps = t.get("repeticoes", "?")
                        forte = t.get("tempo_forte", "?")
                        fraco = t.get("tempo_fraco", "?")
                        rf = t.get("ritmo_repeticao_forte", [])
                        rw = t.get("ritmo_repeticao_fraco", [])
                        rf_str = f"{rf[0]}-{rf[1]}" if len(rf) == 2 else "?"
                        rw_str = f"{rw[0]}-{rw[1]}" if len(rw) == 2 else "?"
                        print(f"     → Fartlek: {reps}x ({forte}s @ {rf_str} / {fraco}s @ {rw_str})")
                        treinos_formatados.append(t)

                weeks_data.append({
                    "semana": week_num,
                    "remaining_weeks": remaining,
                    "atleta": atleta,
                    "treinos": treinos_formatados
                })

            except Exception as e:
                print(f"   ERRO na semana {week_num}: {e}")

            week_num += 1

        if weeks_data:
            try:
                md_file =  save_report_as_md(case, weeks_data)
                print(f"   Relatório salvo: {md_file}")
            except Exception as e:
                print(f"   Falha ao salvar relatório: {e}")

    try:
        generate_master_report(all_cases, all_weeks_data)
    except Exception as e:
        print(f"ERRO ao gerar relatório mestre: {e}")

    
    try:
        json_path = save_all_cases_to_json(all_cases, all_weeks_data)
        print(f"TODOS OS CASOS EXPORTADOS PARA JSON: {json_path}")
    except Exception as e:
        print(f"ERRO ao salvar JSON completo: {e}")

    try:
        generate_master_report(all_cases, all_weeks_data)
    except Exception as e:
        print(f"ERRO ao gerar relatório mestre: {e}")

    print(f"\n{'='*70}")
    print(f" TODOS OS RELATÓRIOS GERADOS! ")
    print(f" → Relatórios individuais: ./relatorios/")
    print(f" → RELATÓRIO MESTRE: ./relatorios/RELATORIO_GERAL.md")
    print(f"{'='*70}")

if __name__ == "__main__":
    run_all_tests_with_reports()