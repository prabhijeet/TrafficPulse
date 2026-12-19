# visualization/dashboard.py

'''
Day 9 — Streamlit Dashboard.
Interactive web dashboard with 5 tabs covering all project layers.
Embeds the LLM chatbot directly in the dashboard.

Tabs:
  1. Network Overview    — live intersection status and queue lengths
  2. Process Mining      — flow distribution and bottleneck analysis
  3. ML Model            — feature importance and prediction accuracy
  4. Agent Performance   — before/after comparison charts
  5. LLM Assistant       — embedded chatbot interface

Run with: streamlit run visualization/dashboard.py
'''

import os
import sys
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.config import BASE_DIR
from agent.metrics import summarize_log, load_summary, pct_change

# paths
LOG_FILE      = os.path.join(BASE_DIR, 'data', 'logs', 'traffic_log.csv')
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
PLOTS_DIR     = os.path.join(BASE_DIR, 'results', 'plots')
ANIMATION_DIR = os.path.join(BASE_DIR, 'results', 'animation')

# page config
st.set_page_config(
    page_title = 'TrafficPulse Dashboard',
    page_icon  = '🚦',
    layout     = 'wide'
)

# custom CSS for dark theme
st.markdown('''
<style>
    .main { background-color: #0d0d1a; }
    .metric-card {
        background-color: #1a1a2e;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #00ff88;
        margin: 5px 0;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 14px;
        font-weight: bold;
    }
</style>
''', unsafe_allow_html=True)


@st.cache_data
def load_log():
    '''Loads and caches traffic log CSV.'''
    return pd.read_csv(LOG_FILE)


@st.cache_data
def load_baseline():
    '''Loads fixed timer baseline metrics.'''
    try:
        return pd.read_csv(
            os.path.join(PROCESSED_DIR, 'baseline_intersection.csv'),
            index_col=0
        )
    except FileNotFoundError:
        return None


@st.cache_data
def load_adaptive():
    '''Loads adaptive agent metrics.'''
    try:
        return pd.read_csv(
            os.path.join(PROCESSED_DIR, 'adaptive_intersection.csv'),
            index_col=0
        )
    except FileNotFoundError:
        return None


@st.cache_data
def load_model_metrics():
    '''Loads the metrics saved by forecasting/train_model.py (None if missing).'''
    try:
        with open(os.path.join(PROCESSED_DIR, 'model_metrics.json')) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


@st.cache_data
def load_features():
    '''Loads engineered feature CSV.'''
    try:
        return pd.read_csv(os.path.join(PROCESSED_DIR, 'features.csv'))
    except FileNotFoundError:
        return None


def tab_network_overview(df):
    '''Tab 1 — Network Overview'''
    st.header('Network Overview')
    st.markdown('Historical results from the 24-hour fixed-timer simulation (simulated traffic, not live data).')

    cars       = df[df['event_type'] != 'signal_change']
    departures = cars[cars['event_type'] == 'car_departed']
    arrivals   = cars[cars['event_type'] == 'car_arrived']

    # headline metrics (same definitions as agent/metrics.py)
    summary = summarize_log(df)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric('Unique Vehicles', f"{summary['unique_vehicles']:,}")
    with col2:
        st.metric('Arrival Events', f"{summary['arrival_events']:,}")
    with col3:
        st.metric('Departure Events', f"{summary['departure_events']:,}")
    with col4:
        st.metric('Avg Wait (per departure)', f"{summary['weighted_mean_wait']:.2f}s")
    with col5:
        st.metric('Max Wait Time', f"{summary['max_wait']:.2f}s")
    st.caption('A vehicle can pass through several intersections, so arrival and '
               'departure events (intersection crossings) outnumber vehicles. '
               'Average wait is the mean over all departure events.')

    st.divider()

    # per intersection metrics
    st.subheader('Per Intersection Performance')
    col1, col2, col3 = st.columns(3)

    for col, int_id in zip([col1, col2, col3],
                           ['INT_1', 'INT_2', 'INT_3']):
        with col:
            int_dep = departures[departures['intersection'] == int_id]
            int_arr = arrivals[arrivals['intersection'] == int_id]
            avg     = round(int_dep['wait_time'].mean(), 2)
            mx      = round(int_dep['wait_time'].max(), 2)
            served  = len(int_dep)
            avg_q   = round(int_arr['queue_length'].mean(), 2)

            is_bottleneck = int_id == 'INT_2'
            color = '🔴' if is_bottleneck else '🟢'

            st.markdown(f'### {color} {int_id}')
            st.metric('Avg Wait', f'{avg}s',
                      delta='bottleneck' if is_bottleneck else None,
                      delta_color='inverse')
            st.metric('Max Wait',    f'{mx}s')
            st.metric('Departure Events', f'{served:,}')
            st.metric('Avg Queue',   f'{avg_q} cars')

    st.divider()

    # hourly arrivals chart
    st.subheader('Cars Arriving Per Hour')
    hourly = arrivals.groupby('hour').size().reset_index(name='count')

    fig = px.bar(
        hourly, x='hour', y='count',
        color='count',
        color_continuous_scale='RdYlGn',
        labels={'hour': 'Hour of Day', 'count': 'Cars Arriving'},
        title='Traffic Volume Throughout the Day'
    )
    fig.update_layout(
        plot_bgcolor='#1a1a2e',
        paper_bgcolor='#1a1a2e',
        font_color='white',
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

    # queue length over time per intersection
    st.subheader('Average Queue Length Per Hour')
    hourly_q = arrivals.groupby(
        ['hour', 'intersection']
    )['queue_length'].mean().reset_index()

    fig2 = px.line(
        hourly_q, x='hour', y='queue_length',
        color='intersection',
        color_discrete_map={
            'INT_1': '#4488ff',
            'INT_2': '#ff4444',
            'INT_3': '#44cc44'
        },
        labels={'hour': 'Hour', 'queue_length': 'Avg Queue (cars)'},
        title='Queue Length Throughout the Day'
    )
    fig2.update_layout(
        plot_bgcolor='#1a1a2e',
        paper_bgcolor='#1a1a2e',
        font_color='white'
    )
    st.plotly_chart(fig2, use_container_width=True)


def tab_process_mining(df):
    '''Tab 2 — Process Mining'''
    st.header('Process Mining')
    st.markdown('Process map (pm4py) and bottleneck analysis (pandas) computed from the simulated event log. The six flow IDs are assigned by the simulator, not discovered by pm4py.')

    cars     = df[df['event_type'] != 'signal_change']
    arrivals = cars[cars['event_type'] == 'car_arrived']

    col1, col2 = st.columns(2)

    with col1:
        st.subheader('Traffic Flow Distribution')
        flow_counts = arrivals[arrivals['flow_id'] != 'N/A']['flow_id'].value_counts()
        fig = px.bar(
            x=flow_counts.index,
            y=flow_counts.values,
            color=flow_counts.values,
            color_continuous_scale='Blues',
            labels={'x': 'Flow ID', 'y': 'Number of Events'},
            title='Events per Traffic Flow'
        )
        fig.update_layout(
            plot_bgcolor='#1a1a2e',
            paper_bgcolor='#1a1a2e',
            font_color='white',
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader('Events Per Intersection')
        int_counts = df.groupby('intersection').size()
        int_counts = int_counts[int_counts.index.isin(['INT_1','INT_2','INT_3'])]
        fig2 = px.pie(
            values=int_counts.values,
            names=int_counts.index,
            color_discrete_map={
                'INT_1': '#4488ff',
                'INT_2': '#ff4444',
                'INT_3': '#44cc44'
            },
            title='Event Distribution'
        )
        fig2.update_layout(
            paper_bgcolor='#1a1a2e',
            font_color='white'
        )
        st.plotly_chart(fig2, use_container_width=True)

    # bottleneck heatmap
    st.subheader('Bottleneck Heatmap — Wait Time by Intersection × Hour')
    departures = cars[cars['event_type'] == 'car_departed']
    pivot = departures.pivot_table(
        values='wait_time',
        index='intersection',
        columns='hour',
        aggfunc='mean'
    ).round(2)

    fig3 = px.imshow(
        pivot,
        color_continuous_scale='YlOrRd',
        labels={'color': 'Avg Wait (s)'},
        title='Wait Time Heatmap'
    )
    fig3.update_layout(
        paper_bgcolor='#1a1a2e',
        font_color='white'
    )
    st.plotly_chart(fig3, use_container_width=True)

    # process map image
    process_map = os.path.join(PLOTS_DIR, '6_process_map.png')
    if os.path.exists(process_map):
        st.subheader('Process Map (pm4py)')
        st.image(process_map, caption='Directly-Follows Graph of the car_arrived and car_departed activities')


def tab_ml_model():
    '''Tab 3 — ML Model'''
    st.header('ML Congestion Forecasting')
    st.markdown('Random Forest model trained to predict the queue length at the next arrival at the same intersection and approach.')

    metrics = load_model_metrics()
    if metrics is None:
        st.warning('Model metrics not found. Run: python main.py --train')
    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric('Model Type', metrics['model'])
        with col2:
            st.metric('R² Score', f"{metrics['r2']:.2f}")
        with col3:
            st.metric('MAE', f"{metrics['mae']:.2f} cars")

        col4, col5, col6 = st.columns(3)
        with col4:
            st.metric('RMSE', f"{metrics['rmse']:.2f} cars")
        with col5:
            st.metric('Training Rows', f"{metrics['train_rows']:,}")
        with col6:
            st.metric('Test Rows', f"{metrics['test_rows']:,}")
        st.caption(f"Split: {metrics['split']}.")

    st.divider()

    # feature importance plot
    fi_plot = os.path.join(PLOTS_DIR, '9_feature_importance.png')
    pred_plot = os.path.join(PLOTS_DIR, '10_predicted_vs_actual.png')

    top = None
    if metrics is not None:
        top = sorted(metrics['feature_importance'].items(),
                     key=lambda kv: -kv[1])[:3]

    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(fi_plot):
            caption = 'Feature Importance'
            if top:
                caption += f' — {top[0][0]} is the largest at {top[0][1]:.3f}'
            st.image(fi_plot, caption=caption)
    with col2:
        if os.path.exists(pred_plot):
            st.image(pred_plot, caption='Predicted vs Actual Queue Length')

    if metrics is not None:
        st.divider()
        st.subheader('Key Insights')
        top_text = ', '.join(f'{name} ({val:.3f})' for name, val in top)
        st.markdown(f'''
    - **Most important features:** {top_text}
    - **R² = {metrics['r2']:.2f}** on the test set: the model explains about {metrics['r2'] * 100:.0f}% of the variance in queue length. This is not a percentage accuracy.
    - **MAE = {metrics['mae']:.2f} cars, RMSE = {metrics['rmse']:.2f} cars** on the test set.
    - The train/test split is random although the data is time-ordered, so these scores may be optimistic for real forecasting.
    ''')


def tab_agent_performance():
    '''Tab 4 — Agent Performance'''
    st.header('Adaptive Agent Performance')
    st.markdown('Fixed timer vs adaptive ML agent — measured over 24-hour simulation.')

    baseline = load_baseline()
    adaptive = load_adaptive()

    if baseline is None or adaptive is None:
        st.warning('Agent comparison data not found. Run agent/evaluate.py first.')
        return

    # headline metrics (saved run summaries, definitions in agent/metrics.py)
    b_sum = load_summary('baseline')
    a_sum = load_summary('adaptive')
    if b_sum is None or a_sum is None:
        st.warning('Run summaries not found. Run: python -m agent.fixed_timer, '
                   'python -m agent.adaptive_agent, python -m agent.evaluate')
        return

    pct_avg = pct_change(b_sum['weighted_mean_wait'], a_sum['weighted_mean_wait'])
    pct_max = pct_change(b_sum['max_wait'], a_sum['max_wait'])
    dep_diff = a_sum['departure_events'] - b_sum['departure_events']

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric('Avg Wait Time (per departure)',
                  f"{a_sum['weighted_mean_wait']:.3f}s",
                  delta=f'{pct_avg:+.1f}%',
                  delta_color='inverse')
    with col2:
        st.metric('Max Wait Time',
                  f"{a_sum['max_wait']:.3f}s",
                  delta=f'{pct_max:+.1f}%',
                  delta_color='inverse')
    with col3:
        st.metric('Departure Events',
                  f"{a_sum['departure_events']:,}",
                  delta=f'{dep_diff:+,}',
                  delta_color='normal')

    pct_unw = pct_change(b_sum['unweighted_mean_wait'], a_sum['unweighted_mean_wait'])
    st.caption(
        f"Fixed timer: {b_sum['weighted_mean_wait']:.3f}s average wait over "
        f"{b_sum['departure_events']:,} departure events. "
        f"Secondary metric, mean of the three intersection averages: "
        f"{b_sum['unweighted_mean_wait']:.3f}s to {a_sum['unweighted_mean_wait']:.3f}s ({pct_unw:+.1f}%). "
        f"Unique vehicles: {b_sum['unique_vehicles']:,} (fixed) vs {a_sum['unique_vehicles']:,} (adaptive); "
        f"arrival events: {b_sum['arrival_events']:,} vs {a_sum['arrival_events']:,}."
    )
    if b_sum['unique_vehicles'] == a_sum['unique_vehicles']:
        st.caption('Both runs use identical externally generated vehicles, routes and travel times; only the signal controller differs. This is a single simulation run with one seed.')
    else:
        st.caption('The two runs generated different numbers of vehicles, so the comparison is not paired. Regenerate both runs with the current code. This is a single simulation run.')

    st.divider()

    # before/after comparison charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader('Average Wait Time Comparison')
        comparison_data = []
        for i in ['INT_1', 'INT_2', 'INT_3']:
            comparison_data.append({
                'Intersection': i,
                'Fixed Timer' : round(baseline.loc[i, 'avg_wait_time'], 2),
                'Adaptive'    : round(adaptive.loc[i, 'avg_wait_time'], 2)
            })
        comp_df = pd.DataFrame(comparison_data)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Fixed Timer',
            x=comp_df['Intersection'],
            y=comp_df['Fixed Timer'],
            marker_color='#ff8844'
        ))
        fig.add_trace(go.Bar(
            name='Adaptive Agent',
            x=comp_df['Intersection'],
            y=comp_df['Adaptive'],
            marker_color='#00cc66'
        ))
        fig.update_layout(
            barmode='group',
            plot_bgcolor='#1a1a2e',
            paper_bgcolor='#1a1a2e',
            font_color='white',
            yaxis_title='Avg Wait Time (seconds)'
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader('Before/After Animation')
        gif_path = os.path.join(ANIMATION_DIR, 'before_after.gif')
        if os.path.exists(gif_path):
            st.image(gif_path, caption='24-hour traffic simulation — Fixed Timer vs Adaptive Agent')
        else:
            static_path = os.path.join(PLOTS_DIR, '14_before_after_static.png')
            if os.path.exists(static_path):
                st.image(static_path, caption='Rush Hour 8am — Fixed Timer vs Adaptive Agent')

    st.divider()
    st.subheader('INT_1 Average Wait Increased Slightly')
    st.markdown('''
    INT_2's average wait fell substantially, while INT_1's average wait rose slightly.
    The reason for the INT_1 increase has **not been analysed**.
    - The simulator controls each intersection independently and does not model queues backing up between intersections
    - This is a single simulation run, so a difference of this size may be run-to-run variation
    - Both controllers received identical externally generated traffic demand. The results come from a single simulation seed and may not generalize to other traffic scenarios
    ''')


def tab_llm_assistant():
    '''Tab 5 — LLM Assistant'''
    st.header('LLM Traffic Assistant')
    st.markdown('Ask questions about the traffic network in plain English.')
    st.markdown('*Powered by Groq + GPT-OSS 120B with tool-calling and RAG*')

    # initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg['role']):
            st.write(msg['content'])

    # example questions
    with st.expander('Example questions'):
        st.markdown('''
        - What is the status of INT_2?
        - Why was there congestion at INT_2 at 8am?
        - Which intersection had the worst performance today?
        - Was the morning commute bad today?
        - Is the adaptive agent actually helping?
        - Which traffic light causes the most delays?
        ''')

    # chat input
    if prompt := st.chat_input('Ask about the traffic network...'):
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        with st.chat_message('user'):
            st.write(prompt)

        with st.chat_message('assistant'):
            with st.spinner('Thinking...'):
                try:
                    from llm.assistant_api import ask_once
                    response = ask_once(prompt)
                except Exception as e:
                    error_msg = str(e)
                    if 'rate_limit' in error_msg or '429' in error_msg:
                        response = '⏳ Daily token limit reached. The Groq free tier allows 100,000 tokens per day. Please try again in a few minutes or tomorrow.'
                    elif 'GROQ_API_KEY' in error_msg or 'api_key' in error_msg:
                        response = '🔑 API key not found. Make sure GROQ_API_KEY is set in your environment.'
                    else:
                        response = f'❌ Something went wrong: {error_msg}'

            st.write(response)
            st.session_state.messages.append(
                {'role': 'assistant', 'content': response}
            )


def main():
    '''Main dashboard entry point.'''
    st.title('🚦 TrafficPulse Dashboard')
    st.markdown('*AI-Powered Smart Traffic Signal Control System*')
    st.divider()

    # load data
    df = load_log()

    # tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        '🌐 Network Overview',
        '⛏️ Process Mining',
        '🤖 ML Model',
        '📊 Agent Performance',
        '💬 LLM Assistant'
    ])

    with tab1:
        tab_network_overview(df)
    with tab2:
        tab_process_mining(df)
    with tab3:
        tab_ml_model()
    with tab4:
        tab_agent_performance()
    with tab5:
        tab_llm_assistant()


if __name__ == '__main__':
    main()