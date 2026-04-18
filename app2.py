import validators, streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_huggingface import ChatHuggingFace

st.set_page_config(page_title="Text Summarization", page_icon=":memo:")
st.title("Summarize text from YouTube or Website")

with st.sidebar:
    hf_api_key = st.text_input("Enter Hugging Face API Key", type="password")

# ✅ Provider-backed chat model (works; no 404)
llm = ChatHuggingFace(
    model="HuggingFaceH4/zephyr-7b-beta",   # good, supported chat model
    huggingfacehub_api_token=hf_api_key,
    temperature=0.3,
    max_new_tokens=300
)

prompt = PromptTemplate.from_template(
    "Write a concise summary of the following content:\n{text}"
)

url = st.text_input("Enter URL")

if st.button("Summarize"):
    if not url:
        st.error("Please enter a URL")
    elif not validators.url(url):
        st.error("Invalid URL")
    elif not hf_api_key:
        st.error("Enter Hugging Face API key")
    else:
        try:
            with st.spinner("Summarizing..."):
                if "youtube.com" in url or "youtu.be" in url:
                    loader = YoutubeLoader.from_youtube_url(url, add_video_info=True)
                else:
                    loader = UnstructuredURLLoader(urls=[url])

                docs = loader.load()
                if not docs:
                    st.error("Could not load content")
                    st.stop()

                docs = docs[:3]  # avoid long inputs

                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                summary = chain.invoke(docs)

                st.subheader("Summary")
                st.write(summary)
        except Exception as e:
            st.error(f"Error: {e}")