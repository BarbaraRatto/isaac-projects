"""Summarize the current confirmed binary-map tables."""
from pathlib import Path
import json
import re
from statistics import mean

HERE = Path(__file__).resolve().parent


def number(value, places=2):
    return '$' + f'{value:.{places}f}'.replace('.', '{,}') + '$'


def main():
    source = HERE / 'tabels_exp1_1.tex'
    groups = source.read_text().split(r'\begin{table}[H]')[1:]
    rows = []
    statistics = []
    for name, group in zip(('A', 'B'), groups):
        measurements = []
        for line in group.splitlines():
            if not re.match(r'^\d+ & ', line):
                continue
            cells = line.split(' & ')
            if not cells[-1].startswith('Successo'):
                continue
            measurements.append([
                float(cell.strip('$').replace('{,}', '.'))
                for cell in cells[3:6]
            ])
        count = len(re.findall(r'^\d+ & ', group, re.M))
        distance, energy, time = map(mean, zip(*measurements))
        speed = mean(distance / time for distance, _, time in measurements)
        statistics.append(dict(map=name, missions=count, successes=len(measurements),
                               mean_path_m=distance, mean_energy_j=energy,
                               mean_time_s=time, mean_speed_m_s=speed))
        rows.append(' & '.join([
            name, f'{len(measurements)}/{count}', number(100*len(measurements)/count, 0),
            number(distance), number(energy, 1), number(time), number(speed),
        ]) + r' \\')
    content = [
        r'\begin{table}[H]', r'\centering',
        r'\caption{Riepilogo delle missioni sulle due mappe binarie con la policy. Le medie comprendono solo i successi.}',
        r'\label{tab:binary-statistiche}', r'\small',
        r'\setlength{\tabcolsep}{5pt}', r'\begin{tabular}{@{}ccccccc@{}}',
        r'\toprule',
        r'Mappa & Successi & \shortstack{Successo\\{}[\%]} & \shortstack{Distanza media\\{}[m]} & \shortstack{Energia media\\{}[J]} & \shortstack{Tempo medio\\{}[s]} & \shortstack{Velocità media\\{}[m/s]} \\',
        r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
    ]
    (HERE / 'binary_statistiche.tex').write_text('\n'.join(content))
    (HERE / 'binary_statistiche.json').write_text(json.dumps(dict(
        source=source.name,
        note='Mean of per-episode path/time, using the current confirmed displayed measurements.',
        statistics=statistics), indent=2) + '\n')


if __name__ == '__main__':
    main()
