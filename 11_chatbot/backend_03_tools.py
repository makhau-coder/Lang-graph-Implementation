from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import AzureChatOpenAI
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from dotenv import load_dotenv
import sqlite3
import requests
import httpx
import os

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

http_client = httpx.Client(verify=False)

llm = AzureChatOpenAI(
    http_client=http_client,
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)

@tool
def search_tool(query: str) -> str:
    """
    Search the internet for general knowledge, current events, or information not found in the local database.
    """
    print("\n\nsearch tool running \n\n\n")
    ddg = DuckDuckGoSearchRun(region="us-en")
    return ddg.run(query)

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    print("\n\n\nusing the calculator tool......\n\n\n")
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}

@tool
def get_weather(city: str) -> dict:
    """
    Fetch the weather of the given city using the API key in the URL
    """

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid=9dfcdc7c5b8c1df68d4c5dc87a917e6d"
    r = requests.get(url,verify=False)
    return r.json()

embedding = AzureOpenAIEmbeddings(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    http_client=http_client
)

model = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    temperature=0.25,
    http_client=http_client
)

# Load existing DB
vectordb = Chroma(
    persist_directory=os.path.join(BASE_DIR, "DB", "Maths"),
    embedding_function=embedding
)

# Setup the Prompt and Chain
prompt = PromptTemplate(
    template="""
Use the following context to answer the maths question.

Context:
{data}

Question:
{query}

If the context is NOT relevant, say "Irrelevant data".

Otherwise:
1. Answer using the context
2. Then explain in simple language
3. Give examples if relevant otherwise no need
4. Say answered from the NCERT maths book
""",
    input_variables=["data", "query"]
)

chain = prompt | model | StrOutputParser()


@tool
def math_rag_tool(query: str) -> str:
    """
    Query the mathematical database to answer math-related questions.
    Input should be a search query or a specific math question of class 10th NCERT.
    """

    print('RAG running.........\n\n\n')

    try:
        retriever = vectordb.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 10}
        )

        raw_documents = retriever.invoke(query)

        context = "\n\n".join([doc.page_content for doc in raw_documents])

        # if not context.strip():
        #     return "I could not find relevant mathematical data in the database to answer this."

        result = chain.invoke({"data": context, "query": query})
        return result
    except requests.exceptions.SSLError:
        return (
            "I could not access the tokenizer/embedding endpoint due to SSL certificate "
            "verification in this network. Please configure your corporate CA certificate "
            "for Python (REQUESTS_CA_BUNDLE/SSL_CERT_FILE) and try again."
        )
    except Exception as exc:
        return f"I hit an error while searching the maths database: {exc}"

#Tools List

tools = [get_weather,calculator,search_tool,math_rag_tool]

llm_with_tools = llm.bind_tools(tools)


#state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


#Functions for graph
tool_node = ToolNode(tools)

def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call"""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {'messages':[response]}


#graph
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START,"chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge('tools',"chat_node")


conn=sqlite3.connect(database=os.path.join(BASE_DIR, "sql2.db"), check_same_thread=False)

# Checkpointer
checkpointer = SqliteSaver(conn=conn)

chatbot=graph.compile(checkpointer=checkpointer)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])

    return list(all_threads)

def reset_db():
    """
    Resets the SQL database by clearing all LangGraph checkpoint tables.
    """
    cursor = conn.cursor()
    cursor.execute("DELETE FROM checkpoints")
    cursor.execute("DELETE FROM checkpoint_blobs")
    cursor.execute("DELETE FROM checkpoint_writes")
    conn.commit()

# initial_state = {
#     'messages': [HumanMessage(content='ABHay is my name')]
# }


# config = {
#     "configurable": {
#         "thread_id": "1"
#     }
# }

# result=chatbot.invoke(initial_state, config=config)

# print(result)


# content=input("Ask:")

# response=chatbot.invoke({"messages": [HumanMessage(content)]})

# print(response["messages"][-1].content)