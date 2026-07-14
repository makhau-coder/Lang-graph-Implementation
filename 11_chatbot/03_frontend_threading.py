import streamlit as st
from backend_03_tools import chatbot, retrieve_all_threads, reset_db

if st.sidebar.button('Reset Database'):
    reset_db()
    # Clear session state keys to force re-initialization
    for key in ['chat_threads', 'message_history', 'thread_id']:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()
from langchain_core.messages import HumanMessage
import uuid

#****************************Utility functions*****************************
def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = []

def load_convo(thread_id):
    return chatbot.get_state(config={'configurable': {'thread_id': thread_id}}).values['messages']

# st.session_state -> dict -> 

#****************************Session Setup*****************************
if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id() 

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()    

add_thread(st.session_state['thread_id'])


#*****************************Sidebar UI******************************
st.sidebar.title('Chatbot with 4 tools')

if st.sidebar.button('New Chat'):
    reset_chat()
    st.rerun()

st.sidebar.header('My convos...')

for thread_id in st.session_state['chat_threads'][::-1]:
    if st.sidebar.button(str(thread_id)):
        st.session_state['thread_id']= thread_id
        messages=load_convo(thread_id)

        temp_messages = []

        for message in messages:
            if isinstance(message, HumanMessage):
                role='user'
            else:
                role='assistant'
            temp_messages.append({'role':role, 'content':message.content})
        st.session_state['message_history']=temp_messages


#*******************************Main UI********************************
# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

#{'role': 'user', 'content': 'Hi'}
#{'role': 'assistant', 'content': 'Hi=ello'}

user_input = st.chat_input('Type here')

if user_input:

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    # first add the message to message_history
    with st.chat_message('assistant'):
        CONFIG={'configurable': {'thread_id': st.session_state['thread_id']}}
        ai_message = st.write_stream(
            message_chunk.content for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config= CONFIG,
                stream_mode= 'messages'
            )
        )
    #Instead chatbot.invoke I used chatbot.stream

    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})