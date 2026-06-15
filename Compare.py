import streamlit as st
from openai import AzureOpenAI
from typing import Dict, Any, List
import os
import logging
from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="Azure OpenAI Tester", layout="wide")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("Comparison-App")

MAX_TOKENS=500

@st.cache_resource
def get_clients():

    client_gpt5 = AzureOpenAI(
        api_key=os.getenv("GPT5_KEY"),
        api_version=os.getenv("GPT5_API_VERSION"),
        azure_endpoint=os.getenv("GPT5_ENDPOINT")
    )

    client_gpt4 = AzureOpenAI(
        api_key=os.getenv("GPT4_KEY"),
        api_version=os.getenv("GPT4_API_VERSION"),
        azure_endpoint=os.getenv("GPT4_ENDPOINT")
    )
    return client_gpt4,client_gpt5
try:
    client_gpt4,client_gpt5=get_clients()

except Exception as e:
    logger.error(f"Failed to initialize Azure clients. Check your .env file. Error: {e}")
    st.stop()



def ask_models(user_prompt: str,system_prompt: str = "You are a helpful assistant.",history: List[Dict[str, str]] = None)-> Dict[str, Any]:
    if history is None:
        history = []

    results = {}

    try:
        logger.info("Sending request to GPT-5 deployment...")

        response5 = client_gpt5.chat.completions.create(
        model=os.getenv("GPT5_DEPLOYMENT"),
        messages=[
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=MAX_TOKENS
    )

        results["gpt-5"] = {
            "response": response5.choices[0].message.content,
            "prompt_tokens": response5.usage.prompt_tokens,
            "completion_tokens": response5.usage.completion_tokens,
            "total_tokens": response5.usage.total_tokens
    }
        logger.info("Successfully received response from GPT-5.")


    except Exception as e:
        logger.error(f"Error calling GPT-5: {str(e)}")
        st.toast(f"⚠️ GPT-5 Failed: {str(e)}")


    try:
        logger.info("Sending request to GPT-4 deployment...")

        response4 = client_gpt4.chat.completions.create(
        model=os.getenv("GPT4_DEPLOYMENT"),
        messages=[
            {"role": "system", "content": system_prompt},
            *history,
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=MAX_TOKENS
    )
        results["gpt-4"] = {
            "response": response4.choices[0].message.content,
            "prompt_tokens": response4.usage.prompt_tokens,
            "completion_tokens": response4.usage.completion_tokens,
            "total_tokens": response4.usage.total_tokens
      }
        logger.info("Successfully received response from GPT-4.")

    except Exception as e:
        logger.error(f"Error calling GPT-4: {str(e)}")
        st.toast(f"⚠️ GPT-4 Failed: {str(e)}")
        st.error(f"{e}")


    return results



st.title("⚖️ Azure OpenAI Model Comparator")
st.markdown("Compare responses and token usage between GPT-4 and GPT-5.")

with st.sidebar:
    st.header("⚙️ Settings")
    system_input = st.text_area("System Prompt:", value="You are a helpful assistant.", height=150)
    st.info("The system prompt sets the behavior of the AI.")

user_input = st.text_area("Enter your prompt:", height=150)

if st.button("Generate Responses", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a prompt first!")
    else:
        with st.spinner("Models are thinking..."):
            results = ask_models(user_input, system_input)

        if not results:
            st.error("Both models failed to return a response. Check your .env.")
        else:
            st.markdown("---Results---")
            cols = st.columns(len(results))

            for idx, (model_name, data) in enumerate(results.items()):
                with cols[idx]:
                    # Create a nice visual card for each model
                    st.subheader(f"🤖 {model_name}")
                    st.caption(f"**Tokens:** Prompt: `{data['prompt_tokens']}` | Completion: `{data['completion_tokens']}` | Total: `{data['total_tokens']}`")
                    st.markdown("---")
                    st.write(data["response"])

