"""Small demo page for ReviewLens: review sentiment, search-box autocomplete, headline writer.

Run:  setup/py.sh -m streamlit run src/reviewlens/app.py
"""
import streamlit as st

from src.common.markdown import strip_links
from src.reviewlens.explain import highlight_html
from src.reviewlens.serving import autocomplete, explain, headline, sentiment

st.set_page_config(page_title="ReviewLens")
st.title("ReviewLens")
st.caption("Models were trained on Amazon product reviews and this shop's product names.")

st.subheader("Is this review positive or negative?")
review = st.text_area("Review", "Lovely lantern, bright and well made. My mother was delighted.", max_chars=2000)
@st.cache_data(show_spinner="Testing which words matter ...")
def why_words(text: str) -> dict:
    return explain(text)                     # about 300 quick runs of the model: do it once per text


out = sentiment(review)                      # runs as soon as the text changes
if "error" in out:
    st.warning(out["error"])
else:
    st.metric(out["label"], f"{out['probability_positive']:.0%} positive")
    why = why_words(review)
    if "words" in why:
        st.markdown("**Why?** The model is run on many versions of the review with random words removed. Green pushed towards positive, red towards negative; darker means stronger.")
        st.html(highlight_html(why["words"]))        # st.html: the user's words are never read as markdown
    if st.button("Suggest a headline"):          # the headline writer is a bigger model, so it only runs on request
        title = headline(review)
        st.write(f"Suggested headline: **{strip_links(title)}**" if title else "The headline model is not available.")

st.subheader("Search box")
typed = st.text_input("Start typing a product name", "white hanging")
words = autocomplete(typed)
st.write("Next word: " + ", ".join(words) if words else "No suggestion.")
