import validators, streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader
from langchain_community.llms import HuggingFaceEndpoint

st.set_page_config(page_title="Text Summarization", page_icon=":memo:")
st.title("Summarize text from YouTube or Website")

with st.sidebar:
    hf_api_key = st.text_input("Enter HuggingFace API Key", type="password")

repo_id = "google/flan-t5-base"

llm = HuggingFaceEndpoint(
    repo_id=repo_id,
    huggingfacehub_api_token=hf_api_key,
    temperature=0.5,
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
        st.error("Enter HuggingFace API key")
    else:
        try:
            with st.spinner("Summarizing..."):

                # Load data
                if "youtube.com" in url or "youtu.be" in url:
                    loader = YoutubeLoader.from_youtube_url(url, add_video_info=True)
                else:
                    loader = UnstructuredURLLoader(urls=[url])

                documents = loader.load()

                if not documents:
                    st.error("Could not load content")
                    st.stop()

                # 🔥 LIMIT CONTENT (important fix)
                documents = documents[:3]  # prevent overload

                # Summarization chain
                chain = load_summarize_chain(
                    llm,
                    chain_type="stuff",
                    prompt=prompt
                )

                # ✅ Use invoke instead of run
                summary = chain.invoke(documents)

                st.subheader("Summary")
                st.write(summary)

        except Exception as e:
            st.error(f"Error: {e}")