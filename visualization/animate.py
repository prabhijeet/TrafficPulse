# visualization/animate.py

'''
Day 9 — Before/After Animation.
Creates a side-by-side animated visualization of the fixed timer run
and the adaptive agent run.

Left side:  Fixed timer   (data/logs/traffic_log.csv)
Right side: Adaptive agent (data/logs/adaptive_log.csv)

Everything shown comes from the two simulation logs and the saved run
summaries: hourly mean queue lengths, the INT_2 signal phase at the start
of each hour, and the wait-time box. Nothing is scaled or typed in.
The dots are only an illustration: their number is proportional to the
INT_2 queue and their positions are random.

Output: results/animation/before_after.gif
'''

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
import pandas as pd
from simulation.config import BASE_DIR
from agent.metrics import load_summary, pct_change

PLOTS_DIR     = os.path.join(BASE_DIR, 'results', 'plots')
ANIMATION_DIR = os.path.join(BASE_DIR, 'results', 'animation')
LOG_FILE      = os.path.join(BASE_DIR, 'data', 'logs', 'traffic_log.csv')
ADAPTIVE_LOG_FILE = os.path.join(BASE_DIR, 'data', 'logs', 'adaptive_log.csv')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')


def load_queue_data(log_path):
    '''
    Loads queue length data from an event log.
    Returns hourly average queue lengths per intersection
    for use in the animation.
    '''
    df       = pd.read_csv(log_path)
    arrivals = df[df['event_type'] == 'car_arrived'].copy()

    # hourly queue per intersection
    hourly = arrivals.groupby(
        ['hour', 'intersection']
    )['queue_length'].mean().round(2).reset_index()

    return hourly


def load_phase_data(log_path):
    '''
    Returns the INT_2 signal_change rows (timestamp, phase) of an event log,
    sorted by time. Each row is the moment a phase started.
    '''
    df = pd.read_csv(log_path)
    sig = df[(df['event_type'] == 'signal_change') &
             (df['intersection'] == 'INT_2')]
    return sig[['timestamp', 'phase']].sort_values('timestamp').reset_index(drop=True)


def phase_at(phase_df, t):
    '''Returns the INT_2 phase that was active at time t (seconds), from the log.'''
    idx = phase_df['timestamp'].searchsorted(t, side='right') - 1
    if idx < 0:
        return 'unknown'
    return phase_df['phase'].iloc[idx]


def queues_for_hour(hourly, hour):
    '''Returns {intersection: mean queue length} for one hour of an event log.'''
    hour_data = hourly[hourly['hour'] == hour]
    return {row['intersection']: row['queue_length']
            for _, row in hour_data.iterrows()}


def create_intersection_diagram(ax, title, color, queue_lengths,
                                phase, frame, is_adaptive=False,
                                metric_text='', metric_color='white'):
    '''
    Draws a single intersection diagram on the given axes.
    Shows the T-shaped network with queue lengths at each approach.

    Args:
        ax           : matplotlib axes to draw on
        title        : "Fixed Timer" or "Adaptive Agent"
        color        : color scheme for this side
        queue_lengths: dict of {intersection: queue_length}
        phase        : current signal phase (NS, EW, BRANCH)
        frame        : current animation frame (for signal cycling)
        is_adaptive  : whether this is the adaptive agent side
        metric_text  : text for the wait-time box (from the saved run summary)
        metric_color : colour of that box
    '''
    ax.clear()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_facecolor('#1a1a2e')

    # title
    ax.text(5, 9.5, title, ha='center', va='top',
            fontsize=11, fontweight='bold', color=color)

    # draw roads
    road_color = '#2d2d4e'

    # horizontal road (INT_1 -- INT_2)
    ax.add_patch(patches.Rectangle((1, 4.5), 8, 1,
                 color=road_color, zorder=1))

    # vertical road (INT_2 -- INT_3)
    ax.add_patch(patches.Rectangle((4.5, 1), 1, 4.5,
                 color=road_color, zorder=1))

    # intersection boxes
    intersections_pos = {
        'INT_1': (2, 5),
        'INT_2': (5, 5),
        'INT_3': (5, 2.5)
    }

    for int_id, (x, y) in intersections_pos.items():
        q = queue_lengths.get(int_id, 0.0)

        # color intensity based on queue length
        intensity = min(1.0, q / 5.0)
        box_color = (
            intensity * 0.8 + 0.1,
            (1 - intensity) * 0.6 + 0.1,
            0.1
        )

        ax.add_patch(patches.FancyBboxPatch(
            (x - 0.6, y - 0.6), 1.2, 1.2,
            boxstyle='round,pad=0.1',
            facecolor=box_color,
            edgecolor=color,
            linewidth=2,
            zorder=3
        ))

        ax.text(x, y, int_id.replace('_', '\n'),
                ha='center', va='center',
                fontsize=7, fontweight='bold',
                color='white', zorder=4)

        # queue indicator below intersection
        ax.text(x, y - 0.95, f'Q:{q:.1f}',
                ha='center', va='center',
                fontsize=7, color='#ffcc00', zorder=4)

    # signal phase indicator at INT_2 (actual phase from the run's log)
    phase_colors = {
        'NS'    : ('#00ff88', '#ff4444'),   # NS green, EW red
        'EW'    : ('#ff4444', '#00ff88'),   # NS red, EW green
        'BRANCH': ('#ff4444', '#ff4444'),   # both red, branch green
    }

    ns_color, ew_color = phase_colors.get(phase, ('#888888', '#888888'))

    # NS signal light
    ax.add_patch(patches.Circle((5, 6.2), 0.2,
                 color=ns_color, zorder=5))
    ax.text(5, 6.2, 'NS', ha='center', va='center',
            fontsize=5, color='black', zorder=6)

    # EW signal light
    ax.add_patch(patches.Circle((6.2, 5), 0.2,
                 color=ew_color, zorder=5))
    ax.text(6.2, 5, 'EW', ha='center', va='center',
            fontsize=5, color='black', zorder=6)

    # BRANCH signal (if applicable)
    branch_color = '#00ff88' if phase == 'BRANCH' else '#ff4444'
    ax.add_patch(patches.Circle((5, 3.7), 0.2,
                 color=branch_color, zorder=5))
    ax.text(5, 3.7, 'BR', ha='center', va='center',
            fontsize=5, color='black', zorder=6)

    # draw animated cars as dots on roads
    np.random.seed(frame * 7 + (1 if is_adaptive else 0))
    int2_queue = queue_lengths.get('INT_2', 0.0)
    n_cars     = max(1, int(int2_queue * 2))

    for _ in range(n_cars):
        cx = np.random.uniform(3.5, 4.4)
        cy = np.random.uniform(4.6, 5.4)
        ax.add_patch(patches.Circle((cx, cy), 0.12,
                     color='#ffcc00', zorder=4))

    # metrics box at bottom (text comes from the saved run summaries)
    ax.text(5, 0.8, metric_text, ha='center', va='center',
            fontsize=8, color=metric_color,
            bbox=dict(boxstyle='round', facecolor='#1a1a2e',
                      edgecolor=metric_color, alpha=0.8))


def create_animation():
    '''
    Creates the full before/after animation and saves as GIF.

    Animation shows 24 hours of traffic cycling through. Each frame is
    one hour of the simulation: mean queue lengths and the INT_2 signal
    phase at the start of that hour, taken from each run's own log.
    '''
    os.makedirs(ANIMATION_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # real outputs of both runs are required; there are no fallback values
    summ_b = load_summary('baseline')
    summ_a = load_summary('adaptive')
    missing = []
    if summ_b is None:
        missing.append('data/processed/baseline_summary.json')
    if summ_a is None:
        missing.append('data/processed/adaptive_summary.json')
    if not os.path.exists(ADAPTIVE_LOG_FILE):
        missing.append('data/logs/adaptive_log.csv')
    if missing:
        print('Cannot create the animation. Missing outputs of the two runs:')
        for m in missing:
            print(f'  {m}')
        print('Run: python -m agent.fixed_timer  and  python -m agent.adaptive_agent')
        return

    print('Loading data...')
    hourly_b = load_queue_data(LOG_FILE)
    hourly_a = load_queue_data(ADAPTIVE_LOG_FILE)
    phases_b = load_phase_data(LOG_FILE)
    phases_a = load_phase_data(ADAPTIVE_LOG_FILE)

    pct_avg = pct_change(summ_b['weighted_mean_wait'], summ_a['weighted_mean_wait'])
    pct_max = pct_change(summ_b['max_wait'], summ_a['max_wait'])
    text_b = (f"Avg wait: {summ_b['weighted_mean_wait']:.2f}s\n"
              f"Max wait: {summ_b['max_wait']:.2f}s")
    text_a = (f"Avg wait: {summ_a['weighted_mean_wait']:.2f}s ({pct_avg:+.1f}%)\n"
              f"Max wait: {summ_a['max_wait']:.2f}s ({pct_max:+.1f}%)")

    # set up figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    fig.patch.set_facecolor('#0d0d1a')
    fig.suptitle('TrafficPulse — Fixed Timer vs Adaptive Agent\nINT_2 Bottleneck Visualization',
                 color='white', fontsize=13, fontweight='bold', y=0.98)

    # hour label
    hour_text = fig.text(0.5, 0.02, 'Hour: 00:00',
                         ha='center', color='white', fontsize=10)
    fig.text(0.5, 0.055,
             'Queues: hourly mean at arrivals. Signals: INT_2 phase at the start of the hour. '
             'Both from each run\'s log. Dots: illustrative (count follows the INT_2 queue).',
             ha='center', color='#aaaaaa', fontsize=6.5)

    def animate(frame):
        hour = frame % 24

        create_intersection_diagram(
            ax1, 'Fixed Timer', '#ff8844',
            queues_for_hour(hourly_b, hour),
            phase_at(phases_b, hour * 3600), frame,
            is_adaptive=False, metric_text=text_b, metric_color='#ff8844'
        )
        create_intersection_diagram(
            ax2, 'Adaptive Agent', '#00ff88',
            queues_for_hour(hourly_a, hour),
            phase_at(phases_a, hour * 3600), frame,
            is_adaptive=True, metric_text=text_a, metric_color='#00ff88'
        )

        hour_label = f'Hour: {hour:02d}:00'
        if 7 <= hour <= 9 or 16 <= hour <= 19:
            hour_label += '{RUSH HOUR}'
        hour_text.set_text(hour_label)

        return []

    print('Creating animation (24 frames)...')
    anim = animation.FuncAnimation(
        fig, animate,
        frames   = 24,
        interval = 500,    # 500ms per frame = ~12 seconds for full day
        blit     = False,
        repeat   = True
    )

    # save as GIF
    output_path = os.path.join(ANIMATION_DIR, 'before_after.gif')
    print(f'Saving animation to {output_path}...')

    writer = animation.PillowWriter(fps=2)
    anim.save(output_path, writer=writer)
    plt.close()

    print(f'Animation saved: {output_path}')
    print('Open results/animation/before_after.gif to view it.')

    # also save a static comparison frame as PNG (hour 8, from the same logs)
    fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 6))
    fig2.patch.set_facecolor('#0d0d1a')
    fig2.suptitle('TrafficPulse — Fixed Timer vs Adaptive Agent (Rush Hour 8am)',
                  color='white', fontsize=13, fontweight='bold')

    create_intersection_diagram(ax3, 'Fixed Timer', '#ff8844',
                                queues_for_hour(hourly_b, 8),
                                phase_at(phases_b, 8 * 3600), 8,
                                is_adaptive=False,
                                metric_text=text_b, metric_color='#ff8844')
    create_intersection_diagram(ax4, 'Adaptive Agent', '#00ff88',
                                queues_for_hour(hourly_a, 8),
                                phase_at(phases_a, 8 * 3600), 8,
                                is_adaptive=True,
                                metric_text=text_a, metric_color='#00ff88')

    static_path = os.path.join(PLOTS_DIR, '14_before_after_static.png')
    plt.savefig(static_path, dpi=150, bbox_inches='tight',
                facecolor='#0d0d1a')
    plt.close()
    print(f'Static frame saved: {static_path}')


if __name__ == '__main__':
    print('TrafficPulse — Day 9 Animation')
    print()
    create_animation()