# llm/assistant_api.py

'''
Day 7 — LLM Assistant using Groq API (GPT-OSS 120B).
Version used after migrating from Ollama + Mistral 7B.

Why we switched from Ollama to Groq:
  - Mistral 7B (local) struggled with multi-step reasoning
  - Confused units (said "minutes" instead of "seconds")
  - Couldn't reliably distinguish small talk from traffic questions
  - Called wrong tools for complex questions
  - GPT-OSS 120B via Groq handled these cases better in manual testing
  - Groq is free tier, near-instant responses (~1-2 seconds)
  - Same tool definitions, same architecture — just a better model

This file is a drop-in replacement for assistant.py.
The ask_once() interface is identical so dashboard.py works with both.
'''

import os
import json
from groq import Groq

# to keep the assistant independent of implementation of each tool, we import the following
from llm.tools import TOOLS, dispatch_tool # this function is responsible for execution of tools

from llm.rag import retrieve

# convert our tool definitions(JSON schema dictionary) to OpenAI-compatible format
# Groq uses the same format as OpenAI
# Helps in change of API integration while the underlying python tool functions remain unchanged
def convert_tools(tools):
    return [ #list comprehension 
        {
            'type'    : 'function',
            'function': {
                'name'       : t['name'],
                'description': t['description'],
                'parameters' : t['input_schema']
            }
        }
        for t in tools
    ]

GROQ_TOOLS = convert_tools(TOOLS)

SYSTEM_PROMPT = '''You are TrafficPulse Assistant, an AI analyst for a simulated 3-intersection
urban traffic network (a prototype; the data comes from a simulation, not live traffic).

You have access to data tools. Always use them — never guess or invent numbers.

NETWORK:
  INT_1 — Western entry/exit, 2-phase signal
  INT_2 — Central junction, main bottleneck, 3-phase signal
  INT_3 — Southern branch entry/exit, 2-phase signal

AVAILABLE TOOLS AND WHEN TO USE THEM:
  get_intersection_status    — status, queues, wait times for one intersection
  get_signal_history         — signal phase history for one intersection
  explain_congestion         — what happened at one intersection at a specific hour
  get_agent_comparison       — fixed timer vs adaptive agent results (use for "did agent help?")
  get_flow_analysis          — analysis of a specific traffic flow (FLOW_1 to FLOW_6)
  get_rush_hour_summary      — morning and evening rush hour data (use for "morning commute" questions)
  get_worst_approaches       — top N worst approaches network-wide (use for "worst bottleneck" questions)
  get_network_summary        — complete network overview (use for "full summary" or broad questions)

BACKGROUND:
  Morning rush: 7-9am | Evening rush: 4-7pm (hours 16-19)
  All wait times are in SECONDS not minutes
  For fixed-timer vs adaptive-agent results, always call get_agent_comparison.
  "Departure events" and "arrival events" count intersection crossings, not vehicles;
  a vehicle crosses several intersections. Use unique_vehicles when a tool provides it.
  The primary average wait is the weighted mean over departure events; the unweighted
  mean (average of the three intersection averages) is secondary. Say which one you quote.

RULES FOR ACCURACY:
  - Use only numbers returned by tools. Do not quote results from memory.
  - Do not explain WHY a result happened unless a tool result or the policy text states it.
    If the cause was not analysed, say so.
  - RELEVANT POLICY SECTIONS describe the intended policy. Any section marked
    NOT IMPLEMENTED is only a proposal; never describe it as how the system behaves.
  - Results come from simulated traffic, so do not present them as real-world performance.

RESPONSE STYLE:
  - 2-4 plain conversational sentences
  - Always cite specific numbers from tool results
  - No bullet points unless explicitly asked
  - Speak like explaining to a non-technical person
  - For human questions like "was traffic bad?" translate to data and answer plainly
'''

# words that indicate the user is asking about traffic
TRAFFIC_KEYWORDS = [
    'int_1', 'int_2', 'int_3', 'intersection', 'wait', 'queue',
    'congestion', 'signal', 'traffic', 'status', 'approach', 'phase',
    'rush', 'agent', 'performance', 'compare', 'worst', 'best',
    'hour', 'cars', 'served', 'summary', 'slow', 'busy', 'fast',
    'tie break', 'tie-break', 'priority', 'policy', 'green', 'rule',
    'timer', 'adaptive', 'predict', 'forecast', 'flow', 'branch',
    'cycle', 'emergency', 'minimum', 'maximum'
]

SMALL_TALK = {
    'hi', 'hello', 'hey', 'thanks', 'thank you', 'ok', 'okay',
    'got it', 'understood', 'good', 'great', 'nice', 'cool',
    'ok bye', 'okay bye', 'see you', 'later', 'good morning',
    'good evening', 'good night', 'sounds good', 'perfect'
}

SMALL_TALK_RESPONSES = {
    'hi'           : 'Hi! Ask me anything about the traffic network.',
    'hello'        : 'Hello! What would you like to know about the intersections?',
    'hey'          : 'Hey! Feel free to ask about INT_1, INT_2, or INT_3.',
    'thanks'       : 'You\'re welcome!',
    'thank you'    : 'Happy to help!',
    'ok'           : 'Sure — what else would you like to know?',
    'okay'         : 'Sure — what else would you like to know?',
    'got it'       : 'Great — anything else?',
    'understood'   : 'Great — anything else?',
    'good'         : 'Glad to hear it! Anything else?',
    'great'        : 'Glad to hear it! Anything else?',
    'cool'         : 'Glad to help! Anything else?',
    'sounds good'  : 'Great — anything else?',
    'perfect'      : 'Glad to help! Anything else?',
    'ok bye'       : 'Goodbye! Come back anytime.',
    'okay bye'     : 'Goodbye! Come back anytime.',
    'see you'      : 'See you later!',
    'good morning' : 'Good morning! Ask me about the traffic network.',
    'good evening' : 'Good evening! Ask me about the traffic network.',
    'good night'   : 'Good night!',
}

def get_rag_context(question):
    '''
    Retrieves relevant policy sections for the user's question.
    The result is appended to the user's message (not the system prompt)
    so the LLM can cite policy rules.
    Returns empty string if retrieval fails — graceful degradation.
    '''
    try:
        context = retrieve(question, top_k=2) 
        # k =2 is because we want to override default and retrive fewer chunks so that prompt is shorter and has fewer token consumptions
        return f'\n\nRELEVANT POLICY SECTIONS:\n{context}'
    except Exception:
        return ''

def is_small_talk(text):
    '''Returns True if message is conversational, not a traffic question.'''

    normalized = text.lower().strip().rstrip('!?.') # "HELlo ??" --> hello
    if normalized in SMALL_TALK:
        return True
    has_traffic = any(kw in text.lower() for kw in TRAFFIC_KEYWORDS) # any() : returns true if any 1 traffic keyword is present
    
    if len(text.split()) <= 3 and not has_traffic:
        return True
    return False


def run_agentic_loop(client, messages): #Groq API, qn 
    '''
    IMP FUNCTION -- Communicates with LLM and executes requested tools and returns final answer 

    Runs the tool-calling loop until the model gives a final response.
    Groq supports native tool_calls — no manual parsing needed.
    The model automatically decides which tools to call and when to stop.

    Returns the final response text.
    '''
    while True:
        #creating response object by calling the Groq API with the model and messages
        response = client.chat.completions.create( #client - Groq client object for communication with API
            model = 'openai/gpt-oss-120b',
            messages    = messages,
            tools       = GROQ_TOOLS,
            tool_choice = 'auto',
            max_tokens  = 1024,
            temperature = 0.3    # Reduces randomness in generation -- lower = more consistent, less creative
        )

        message       = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        messages.append(message)

        if finish_reason == 'stop':
            # model gave final answer
            return message.content

        elif finish_reason == 'tool_calls':
            # model wants to call tools — dispatch all of them
            for tool_call in message.tool_calls:
             # the response from model can contain tool_calls as Groq is native to tool calling
             # and also the model can call multiple tools in a single response

                tool_name  = tool_call.function.name # extracting tool_name
                tool_input = json.loads(tool_call.function.arguments) 
                # extracting arguments  json.loads converts string to python dictionary as dispatch_tool recieves arguments in form of dict

                print(f'  [calling {tool_name}...]')
                result = dispatch_tool(tool_name, tool_input)

                # truncate very long results to avoid context overflow
                # 2000 chars is enough for the model to get key data
                if len(result) > 2000:
                    result = result[:2000] + '\n...(truncated for context length)'

                # send result back to model
                messages.append({
                    'role'        : 'tool',
                    'tool_call_id': tool_call.id,
                    'content'     : result
                })

        else:
            return f'Unexpected finish reason: {finish_reason}'


def run_conversation():
    '''
    Main conversation loop using Groq + openai/gpt-oss-120b
    Handles small talk, single tools, and multi-tool questions.
    Near-instant responses via Groq's fast inference.
    '''

    # Initialize Groq client, which handles communication with the Groq API and the GPT-OSS 120B model.
    # Environment Variable GROQ_API_KEY is directly retrived by the SDK from the system environment.
    client   = Groq() 

    # Python list that stores conversation history. Each message is a dict with 'role' and 'content'.
    #Why? -- so that LLM can undeerstand previous questions and responses when answering followup questions. This is important for context and continuity in conversation.
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]

    print('=' * 55)
    print('TrafficPulse Assistant (Groq — openai/gpt-oss-120b)')
    print('=' * 55)
    print('Ask about the traffic network. Type "quit" to exit.')
    print('=' * 55)
    print()

    while True:
        try:
            user_input = input('You: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nGoodbye!')
            break

        if not user_input:
            continue

        if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
            print('Goodbye!')
            break

        # handle small talk without calling the LLM, and avoid unnecessary API calls and RAG calls
        normalized = user_input.lower().strip().rstrip('!?.')
        if is_small_talk(user_input):
            reply = SMALL_TALK_RESPONSES.get(
                normalized,
                'Feel free to ask anything about the traffic network!'
            )
            messages.append({'role': 'user',      'content': user_input})
            messages.append({'role': 'assistant', 'content': reply})
            print(f'\nAssistant: {reply}\n')
            continue

        # # traffic question — run agentic loop only without RAG context (for comparison)
        # messages.append({'role': 'user', 'content': user_input})
        # print('  [thinking...]')
        # response = run_agentic_loop(client, messages)
        # print(f'\nAssistant: {response}\n')

        # traffic question — retrieve relevant policy + run agentic loop
        rag_context = get_rag_context(user_input)
        full_input  = user_input + rag_context

        messages.append({'role': 'user', 'content': full_input})
        print('  [thinking...]')

        response = run_agentic_loop(client, messages)
        print(f'\nAssistant: {response}\n')


def ask_once(question: str) -> str: # handles the question 
    '''
    Single-question interface for Streamlit dashboard on Day 9.
    Identical interface to assistant.py so dashboard works with both.
    '''
    if is_small_talk(question):
        normalized = question.lower().strip().rstrip('!?.')
        return SMALL_TALK_RESPONSES.get(
            normalized,
            'Feel free to ask anything about the traffic network!'
        )

    client   = Groq()
    rag_context = get_rag_context(question)
    full_input = question + rag_context
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user',   'content': full_input}
    ]

    return run_agentic_loop(client, messages)


if __name__ == '__main__':
    run_conversation()


"""
 Limitations:
    Dashboard saves the previous conversation in a session state for display, and only passes latest questions to ask_once()
    but assistant does not recieve that history and so cannot answer followup questions.

"""