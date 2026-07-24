## Install your model

- can use ollama

- windows: https://ollama.com/download
- Linux/macOS: curl -fsSL https://ollama.com/install.sh | sh

- get a model
    - `ollama pull <model>`
    - update lines `60` and `91` with model name


## Create virtual python environment

- python -m venv venv
- Activate environment:
    - macOS / Linux: `source venv/bin/activate`
    - Windows: `venv\Scripts\activate`

- Install libraries
    - `pip install langchainhub langchain_core langchain_ollama langchain`


## add questions
- locate Run Agent section (line 102)
- with this following format, add your question, can add as many questions are you want
    - `run_agent(agent_runnable, "<your question>")`

## run local agent

- `.venv/bin/python /home/qdev/code_env/ai/local_agent/agent_local.py`
- can update line 67, `num_ctx` var in the get_agent_llm() function if you need more resources for complex or lengthy convos 