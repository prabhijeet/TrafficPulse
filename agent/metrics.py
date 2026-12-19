# agent/metrics.py

'''
Shared network-level metrics for TrafficPulse.

One place defines how the headline numbers are calculated, so that the
evaluation report, dashboard, animation and LLM tools all agree.

Definitions:
  unique_vehicles      distinct car_id values (one per vehicle)
  arrival_events       'car_arrived' rows; a vehicle that passes through
                       several intersections creates several arrival events
  departure_events     'car_departed' rows (intersection crossings), the same
                       idea for departures; this is NOT the number of vehicles
  weighted_mean_wait   mean wait over all departure events (PRIMARY metric)
  unweighted_mean_wait mean of the three per-intersection mean waits
                       (SECONDARY metric; every intersection counts equally,
                       whatever its traffic volume)
  max_wait             largest single wait time (seconds)

Each run (fixed timer, adaptive agent) saves its summary to
data/processed/<name>_summary.json. Consumers load it with load_summary().
If the file is missing they must say so; there are no fallback values.
'''

import json
import os
from simulation.config import BASE_DIR

PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')


def summarize_log(df):
    '''
    Computes the network-level metrics from an event log DataFrame
    (columns: car_id, event_type, intersection, wait_time).
    signal_change rows are ignored.
    '''
    cars       = df[df['event_type'] != 'signal_change']
    arrivals   = cars[cars['event_type'] == 'car_arrived']
    departures = cars[cars['event_type'] == 'car_departed']

    per_intersection = departures.groupby('intersection')['wait_time'].mean()

    return {
        'unique_vehicles'     : int(cars['car_id'].nunique()),
        'arrival_events'      : int(len(arrivals)),
        'departure_events'    : int(len(departures)),
        'weighted_mean_wait'  : float(departures['wait_time'].mean()),
        'unweighted_mean_wait': float(per_intersection.mean()),
        'max_wait'            : float(departures['wait_time'].max()),
    }


def summary_path(name):
    return os.path.join(PROCESSED_DIR, f'{name}_summary.json')


def save_summary(name, df):
    '''Computes and saves the summary for one run ("baseline" or "adaptive").'''
    summary = summarize_log(df)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    with open(summary_path(name), 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


def load_summary(name):
    '''Returns the saved summary dict, or None if it has not been generated.'''
    try:
        with open(summary_path(name)) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def pct_change(old, new):
    '''Percentage change from old to new (negative = decrease).'''
    return (new - old) / old * 100
