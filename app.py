# app.py
import streamlit as st
import re
import hashlib
import random
from io import StringIO

st.set_page_config(page_title="Plagiarism Checker (MinHash + LSH)", layout="centered")

###########################
# Text processing helpers #
###########################

def preprocess(text):
    """Lowercase, remove non-alphanumeric characters, collapse spaces."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def shingles(text, k=5):
    """Return a set of k-word shingles from text."""
    words = text.split()
    if len(words) == 0:
        return set()
    if len(words) < k:
        return {" ".join(words)}
    s = set()
    for i in range(len(words) - k + 1):
        s.add(" ".join(words[i:i+k]))
    return s

###########################
# Hashing / MinHash utils #
###########################

def _hash_shingle(shingle):
    """Return a 64-bit-ish integer hash for a shingle (stable)."""
    # Use sha1 then convert to int; reduce via modulo later
    return int(hashlib.sha1(shingle.encode('utf-8')).hexdigest(), 16)

def make_minhash_funcs(num_hashes, seed=42):
    """Return list of (a,b,prime) params for hash functions of form (a*x + b) % prime."""
    random.seed(seed)
    # A large prime; using 2^61-1 (a Mersenne prime) is common
    prime = 2305843009213693951
    funcs = []
    for _ in range(num_hashes):
        a = random.randrange(1, prime-1)
        b = random.randrange(0, prime-1)
        funcs.append((a,b,prime))
    return funcs

def minhash_signature(shingle_set, funcs):
    """Compute MinHash signature (list of ints) for a set of shingles."""
    if not shingle_set:
        return [2**63-1] * len(funcs)
    hashed = [ _hash_shingle(s) for s in shingle_set ]
    sig = []
    for (a,b,p) in funcs:
        minv = min(((a * h + b) % p) for h in hashed)
        sig.append(minv)
    return sig

def minhash_similarity(sig1, sig2):
    """Estimate similarity as fraction of equal components in signatures."""
    if not sig1 or not sig2:
        return 0.0
    equal = sum(1 for a,b in zip(sig1,sig2) if a==b)
    return equal / len(sig1)

###########################
# LSH banding (candidate) #
###########################

def lsh_candidates(sig, bands, rows):
    """
    Return band signatures list for a signature vector.
    bands * rows must equal len(sig).
    Each band signature is a tuple (band_index, hash_of_band_tuple).
    """
    if bands * rows != len(sig):
        raise ValueError("bands * rows must equal signature length")
    band_sigs = []
    for b in range(bands):
        start = b * rows
        band_tuple = tuple(sig[start:start+rows])
        # Reduce band tuple to an integer hash for bucket ID
        band_hash = hashlib.sha1(repr(band_tuple).encode('utf-8')).hexdigest()
        band_sigs.append((b, band_hash))
    return band_sigs

###########################
# Exact Jaccard similarity#
###########################

def jaccard(s1, s2):
    if not s1 and not s2:
        return 1.0
    inter = len(s1.intersection(s2))
    union = len(s1.union(s2))
    return inter / union if union else 0.0

###########################
# Streamlit UI & logic    #
###########################

st.title("Plagiarism Detection — MinHash + LSH")
st.write("Upload two `.txt` files (or paste text). The app shows exact Jaccard similarity (based on k-word shingles), an estimated MinHash similarity, and an LSH-based candidate check.")

col1, col2 = st.columns(2)

with col1:
    uploaded_1 = st.file_uploader("Upload Document 1 (txt)", type=["txt"], key="u1")
    text1_area = st.text_area("Or paste Document 1 here", height=150, key="t1")

with col2:
    uploaded_2 = st.file_uploader("Upload Document 2 (txt)", type=["txt"], key="u2")
    text2_area = st.text_area("Or paste Document 2 here", height=150, key="t2")

# Parameters
st.sidebar.header("Parameters")
k = st.sidebar.number_input("Shingle size (k words)", min_value=1, max_value=10, value=5, step=1)
num_hashes = st.sidebar.selectbox("Number of MinHash signatures", options=[64, 128, 256], index=1)
# LSH banding: choose bands and rows such that bands*rows == num_hashes
st.sidebar.write("LSH banding (bands * rows must equal num_hashes)")
bands = st.sidebar.selectbox("Bands", options=[1,2,4,8,16,32], index=2)
rows = int(num_hashes // bands) if bands != 0 else num_hashes
st.sidebar.markdown(f"Rows per band = {rows}")
st.sidebar.caption("If bands*rows != num_hashes, the app will auto-adjust rows to match.")

run_button = st.button("Check Similarity")

def read_uploaded(upl, area_text):
    if upl is not None:
        try:
            b = upl.read()
            if isinstance(b, bytes):
                return b.decode('utf-8', errors='ignore')
            return str(b)
        except Exception as e:
            st.error(f"Error reading uploaded file: {e}")
            return ""
    else:
        return area_text or ""

if run_button:
    t1 = read_uploaded(uploaded_1, text1_area)
    t2 = read_uploaded(uploaded_2, text2_area)

    if not t1.strip() or not t2.strip():
        st.error("Please provide text for both documents (either upload or paste).")
    else:
        # Preprocess & shingles
        p1 = preprocess(t1)
        p2 = preprocess(t2)
        s1 = shingles(p1, k=k)
        s2 = shingles(p2, k=k)

        st.markdown("### Shingles (sample)")
        with st.expander("Show up to 10 shingles from Doc1"):
            st.write(list(s1)[:10])
        with st.expander("Show up to 10 shingles from Doc2"):
            st.write(list(s2)[:10])

        exact_j = jaccard(s1, s2)
        st.write(f"**Exact Jaccard similarity (shingle-based):** {exact_j*100:.2f}%")

        # Make MinHash funcs
        funcs = make_minhash_funcs(num_hashes)
        sig1 = minhash_signature(s1, funcs)
        sig2 = minhash_signature(s2, funcs)
        est = minhash_similarity(sig1, sig2)
        st.write(f"**MinHash estimated similarity:** {est*100:.2f}%")

        # LSH candidate check
        # adjust rows so bands*rows == num_hashes
        if bands <= 0:
            bands = 1
        if bands * rows != num_hashes:
            rows = num_hashes // bands
            # if still mismatch (e.g., not divisible), set bands=1
            if bands * rows != num_hashes:
                bands = 1
                rows = num_hashes

        b_sigs1 = lsh_candidates(sig1, bands, rows)
        b_sigs2 = lsh_candidates(sig2, bands, rows)

        # Check if any band hashes are equal (same bucket) -> candidate pair
        same_bands = []
        for (b1, h1) in b_sigs1:
            for (b2, h2) in b_sigs2:
                if b1 == b2 and h1 == h2:
                    same_bands.append(b1)

        if same_bands:
            st.success(f"LSH candidate: Documents share identical band buckets in {len(set(same_bands))} band(s). Possible similar pair.")
            st.write("Bands matched:", sorted(set(same_bands)))
        else:
            st.info("LSH check: No matching band buckets. Documents unlikely to be similar (according to current LSH settings).")

        # Verdict
        if exact_j >= 0.7 or est >= 0.7:
            verdict = "Highly similar / Possible plagiarism"
            st.error(f"VERDICT: {verdict}")
        elif exact_j >= 0.3 or est >= 0.3:
            verdict = "Partially similar"
            st.warning(f"VERDICT: {verdict}")
        else:
            verdict = "Not similar"
            st.success(f"VERDICT: {verdict}")

        # optional: show confusion between exact and estimated
        st.markdown("---")
        st.write("**Notes:**")
        st.write("- Exact Jaccard is sensitive to exact matching shingles. MinHash gives an approximation that's faster for large datasets.")
        st.write("- Tune `k` (shingle size) and number of hashes for more/less sensitivity.")
