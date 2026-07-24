import os
from langchainhub import Client
# from langchain.agents import tool
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
# from langchain.tools import tool
import datetime
# from langchain_classic.agents import AgentExecutor, create_tool_calling_agent

# define tools
# LangChain @tool simplifies wrapping functions for agent use
@tool
def get_current_datetime(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """
    Returns the current date and time,  defaults to '%Y-%m-%d %H:%M:%S'.
    """
    try:
        return datetime.datetime.now().strftime(format)
    except Exception as e:
        return f"Error formatting date/time: {e}"

# List of tools the agent can use
tools = [get_current_datetime]
print("Custom tool defined.")

# create agent executor
# deprecated, now the object returned from create_agent manages the tool-calling loop
# agentExecutor is legacy execution from older LangChain (now in langchain_classic)
# def create_agent_executor(agent, tools):
#     """Creates the agent executor."""
#     agent_executor = AgentExecutor(
#         agent=agent,
#         tools=tools,
#         verbose=True # Set to True to see agent thoughts and tool calls
#     )
#     print("Agent executor created.")
#     return agent_executor

# build agent
def build_agent(llm, tools, prompt):
    """Builds the tool-calling agent runnable."""
    agent = create_agent(model=llm, tools=tools, system_prompt=prompt)
    print("Agent runnable created.")
    return agent

# create agent prompt
def get_agent_prompt(prompt_hub_name="hwchase17/openai-tools-agent"):
    """Pulls the agent prompt template from LangChain Hub."""
    # This prompt is designed for OpenAI but often works well with other tool-calling models.
    # Alternatively, define a custom ChatPromptTemplate.
    client = Client()
    prompt = client.pull(prompt_hub_name)
    print(f"Pulled agent prompt from Hub: {prompt_hub_name}")
    # print("Prompt Structure:")
    # prompt.pretty_print() # Uncomment to see the prompt structure
    return prompt

# configure agent llm
def get_agent_llm(model_name="qwen3:8b", temperature=0):
    """Initializes the ChatOllama model for the agent."""
    # Ensure Ollama server is running (ollama serve)
    llm = ChatOllama(
        model=model_name,
        temperature=temperature # Lower temperature for more predictable tool use
        # Consider increasing num_ctx if expecting long conversations or complex reasoning
        # num_ctx=8192
    )
    print(f"Initialized ChatOllama agent LLM with model: {model_name}")
    return llm

# Run agent
def run_agent(agent_runnable, user_input):
    """Runs the agent executor with the given input."""
    print("\nInvoking agent...")
    print(f"Input: {user_input}")
    # response = executor.invoke({"input": user_input})

    # doing this now instead of using AgentExecutor, create_agent is designed to be invoked with agent.invoke()
    response = agent_runnable.invoke({"messages": [{"role": "user", "content": user_input}]})
    print("\nAgent Response:")
    # print(response['output'])
    # create_agent will append responses to the message history block
    print(response["messages"][-1].content)

# --- Main Execution ---
if __name__ == "__main__":
    # 1. Define Tools (already done above)

    # 2. Get Agent LLM
    agent_llm = get_agent_llm(model_name="qwen3:8b") # Use the chosen Qwen 3 model

    # 3. Get Agent Prompt
    agent_prompt = get_agent_prompt()

    # 4. Build Agent Runnable
    agent_runnable = build_agent(agent_llm, tools, agent_prompt)

    # 5. Create Agent Executor
    # agent_executor = create_agent_executor(agent_runnable, tools)

    # 6. Run Agent
    run_agent(agent_runnable, "What is the current date?")
    run_agent(agent_runnable, "What time is it right now? Use HH:MM format.")
    run_agent(agent_runnable, "Tell me a joke.")
    # run_agent(agent_runnable, "are you able to output your resource usage?") 
