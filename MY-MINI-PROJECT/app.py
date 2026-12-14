
import os, json, re
import pandas as pd
import streamlit as st
try:
    from groq import Groq
except ImportError:
    Groq = None

st.set_page_config(page_title="Hotel Review Complaint Extractor", page_icon="🏨", layout="wide")
st.markdown('''
<style>
.main .block-container{padding-top:1.5rem}
.hero{padding:22px;border-radius:14px;background:linear-gradient(110deg,#eaf4ff,#f6efff);margin-bottom:18px}
.hero h1{margin:0;color:#17324d}.hero p{margin:6px 0 0;color:#526579}
</style>
<div class="hero"><h1>🏨 Hotel Review Complaint Extractor</h1>
<p>AI-powered hotel feedback analysis, complaint classification and management insights.</p></div>
''', unsafe_allow_html=True)

REQUIRED=["review_id","hotel_branch","review_date","rating","review_text"]
ALIASES={
 "review_id":["review_id","id","reviewid","feedback_id"],
 "hotel_branch":["hotel_branch","branch","hotel","hotel_name","property"],
 "review_date":["review_date","stay_month","date","created_at","timestamp","month"],
 "rating":["rating","stars","score","review_rating"],
 "review_text":["review_text","review","comment","feedback","text","comments"]}
DEPARTMENTS=["Housekeeping","Front Desk","Food","Maintenance","Billing","Other"]
SEVERITIES=["Low","Medium","High","Critical"]

def secret(name, default=""):
    try:
        value=st.secrets.get(name,default)
        if value: return str(value).strip()
    except Exception: pass
    return os.getenv(name,default).strip()

def normalize(raw):
    df=raw.copy()
    df.columns=[re.sub(r"[^a-z0-9_]", "", re.sub(r"[\s\-]+","_",str(c).strip().lower())) for c in df.columns]
    rename={}
    for target, aliases in ALIASES.items():
        for alias in aliases:
            if alias in df.columns:
                rename[alias]=target
                break
    df=df.rename(columns=rename)
    missing=[c for c in REQUIRED if c not in df.columns]
    if missing: return None,missing
    df=df[REQUIRED].copy()
    df["review_id"]=df["review_id"].fillna("").astype(str)
    df["hotel_branch"]=df["hotel_branch"].fillna("Unknown").astype(str)
    df["review_text"]=df["review_text"].fillna("").astype(str).str.strip()
    df["rating"]=pd.to_numeric(df["rating"],errors="coerce")
    df["review_date"]=pd.to_datetime(df["review_date"],errors="coerce")
    df=df.dropna(subset=["rating","review_date"])
    df=df[df["review_text"].str.len()>0]
    df["rating"]=df["rating"].clip(1,5)
    df["review_date"]=df["review_date"].dt.strftime("%Y-%m-%d")
    df=df.reset_index(drop=True)
    if df.empty: return None,["No valid rows. Check review_date, rating and review_text values."]
    return df,[]

def demo_data():
    examples=[
    ("Grand Palace",5,"The room was spotless and housekeeping was very helpful."),
    ("City Comfort",2,"The bathroom was not clean and towels were missing."),
    ("Ocean View",1,"The air conditioner was broken and nobody came to repair it."),
    ("Grand Palace",4,"Check-in was quick and front desk staff were polite."),
    ("City Comfort",2,"Breakfast was cold and restaurant service was very slow."),
    ("Ocean View",3,"The room was comfortable but Wi-Fi kept disconnecting."),
    ("Airport Inn",1,"I was charged twice and billing staff did not explain the extra fee."),
    ("Grand Palace",5,"Excellent service, clean room and comfortable bed."),
    ("City Comfort",2,"There was loud noise from the corridor throughout the night."),
    ("Airport Inn",3,"The room smelled unpleasant."),
    ("Ocean View",4,"Beautiful view and friendly reception staff."),
    ("City Comfort",1,"The shower was leaking and the floor became wet."),
    ("Airport Inn",5,"Very clean room and fast check-out."),
    ("Grand Palace",2,"The front desk took too long to resolve my booking issue."),
    ("Ocean View",3,"Room service order arrived late."),
    ("Airport Inn",2,"The lift was not working and staff did not offer assistance."),
    ("Grand Palace",4,"Good breakfast and comfortable stay."),
    ("City Comfort",1,"The bedsheets had stains and the room was not cleaned."),
    ("Ocean View",5,"Wonderful staff and excellent maintenance."),
    ("Airport Inn",2,"The internet was very slow and the TV remote was missing.")]
    rows=[]
    for i in range(100):
        branch,rating,review=examples[i%len(examples)]
        rows.append({"review_id":f"REV{i+1:03d}","hotel_branch":branch,
          "review_date":pd.Timestamp("2026-01-03")+pd.Timedelta(days=i*3),
          "rating":rating,"review_text":review})
    return pd.DataFrame(rows)

def local_extract(review,rating):
    t=review.lower()
    rules={
      "Housekeeping":["clean","dirty","towel","bedsheet","stain","bathroom","cleaned"],
      "Front Desk":["check-in","check in","reception","front desk","booking","check-out"],
      "Food":["breakfast","food","restaurant","meal","room service"],
      "Maintenance":["air conditioner","broken","leak","leaking","wifi","wi-fi","internet","lift","remote"],
      "Billing":["charged","charge","billing","payment","refund","fee"]}
    dept="Other"
    for name,words in rules.items():
        if any(w in t for w in words):
            dept=name
            break
    complaint_terms=["not","no ","missing","slow","broken","dirty","poor","late","leak","charged","noise","disconnect","stain","unpleasant","twice"]
    if rating>=4 and not any(w in t for w in complaint_terms): return None
    severity="Critical" if rating<=1 else "High" if rating<=2 else "Medium" if rating<=3 else "Low"
    return {"complaint":review[:200],"department":dept,"severity":severity,
      "evidence":review[:200],
      "management_response":"We are sorry for the inconvenience. Our team will investigate this feedback and take appropriate corrective action."}

def groq_extract(client,model,row):
    prompt=f'''Read this hotel review and return ONLY JSON.
If there is no complaint, return {{"has_complaint": false}}.
Otherwise use keys: has_complaint (true), complaint, department, severity, evidence, management_response.
department must be one of {DEPARTMENTS}; severity must be one of {SEVERITIES}.
Evidence must be an exact phrase copied from the review. Do not invent facts.
Review ID: {row.review_id}
Branch: {row.hotel_branch}
Rating: {row.rating}
Review: {row.review_text}'''
    response=client.chat.completions.create(
      model=model,
      messages=[{"role":"system","content":"You extract structured hotel complaints. Return JSON only."},
                {"role":"user","content":prompt}],
      temperature=0.1,max_tokens=450,response_format={"type":"json_object"})
    data=json.loads(response.choices[0].message.content or "{}")
    if not data.get("has_complaint",False): return None
    result={"complaint":str(data.get("complaint","")).strip() or row.review_text,
      "department":str(data.get("department","Other")).strip(),
      "severity":str(data.get("severity","Medium")).strip(),
      "evidence":str(data.get("evidence","")).strip(),
      "management_response":str(data.get("management_response","")).strip()}
    if result["department"] not in DEPARTMENTS: result["department"]="Other"
    if result["severity"] not in SEVERITIES: result["severity"]="Medium"
    if not result["evidence"] or result["evidence"].lower() not in row.review_text.lower():
        result["evidence"]=row.review_text[:200]
    if not result["management_response"]:
        result["management_response"]="We are sorry for the inconvenience. We will investigate and take corrective action."
    return result

st.sidebar.header("📂 Upload Reviews")
upload=st.sidebar.file_uploader("Upload hotel_reviews.csv",type=["csv"])
df=None
source="Sample demonstration data"
if upload is not None:
    try:
        df,issues=normalize(pd.read_csv(upload))
        if issues:
            st.sidebar.error("CSV issue: "+", ".join(issues))
            df=None
        else:
            source=upload.name
            st.sidebar.success("CSV uploaded successfully!")
    except Exception as e: st.sidebar.error(f"Could not read CSV: {e}")
if df is None and upload is None and os.path.exists("data/hotel_reviews.csv"):
    try:
        df,issues=normalize(pd.read_csv("data/hotel_reviews.csv"))
        if issues:
            st.sidebar.warning("Local CSV issue: "+", ".join(issues))
            df=None
        else:
            source="data/hotel_reviews.csv"
            st.sidebar.success("Loaded data/hotel_reviews.csv")
    except Exception as e: st.sidebar.warning(f"Could not load local CSV: {e}")
if df is None:
    df=demo_data()
    st.sidebar.info("Using built-in demo reviews.")
st.sidebar.caption(f"Data source: {source}")
st.sidebar.divider()
st.sidebar.header("🔎 Filters")
branches=sorted(df.hotel_branch.unique().tolist())
chosen=st.sidebar.multiselect("Hotel Branch",branches,default=branches)
rating_range=st.sidebar.slider("Rating Range",1,5,(1,5))
view=df[df.hotel_branch.isin(chosen)&df.rating.between(*rating_range)].copy()
if view.empty:
    st.warning("No reviews match these filters. Change the branch or rating range.")
    st.stop()

st.subheader("📊 Hotel Review Dashboard")
a,b,c,d=st.columns(4)
a.metric("Total Reviews",len(view))
b.metric("Average Rating",f"{view.rating.mean():.2f} / 5")
c.metric("Hotel Branches",view.hotel_branch.nunique())
d.metric("Low Ratings (1–2)",int((view.rating<=2).sum()))
left,right=st.columns(2)
with left:
    st.markdown("#### Rating Distribution")
    st.bar_chart(view.rating.astype(int).value_counts().reindex([1,2,3,4,5],fill_value=0))
with right:
    st.markdown("#### Average Rating by Branch")
    st.bar_chart(view.groupby("hotel_branch").rating.mean().sort_values(ascending=False))
st.markdown("#### Monthly Rating Trend")
trend=view.copy()
trend["month"]=pd.to_datetime(trend.review_date).dt.to_period("M").astype(str)
st.line_chart(trend.groupby("month").rating.mean())
st.markdown("#### Customer Reviews")
st.dataframe(view.sort_values("review_date",ascending=False),use_container_width=True,hide_index=True)

st.divider()
st.subheader("🤖 AI Complaint Extraction")
st.write("Analyse customer reviews to identify complaints, responsible departments, severity and suggested responses.")
api_key=secret("GROQ_API_KEY")
model="openai/gpt-oss-120b"
if not api_key:
    st.caption("AI service is not configured; built-in demo analysis will be used.")
if "results" not in st.session_state: st.session_state.results=None
if st.button("🚀 Analyse All Reviews",type="primary"):
    client=None
    use_groq=bool(api_key and Groq is not None)
    if use_groq:
        try: client=Groq(api_key=api_key)
        except Exception as e:
            st.error(f"Could not initialise Groq: {e}")
            use_groq=False
    output=[]
    errors=[]
    progress=st.progress(0)
    status=st.empty()
    for i,(_,row) in enumerate(view.iterrows(),start=1):
        status.info(f"Analysing review {i} of {len(view)}: {row.review_id}")
        try:
            item=groq_extract(client,model,row) if use_groq else local_extract(row.review_text,float(row.rating))
            method="Groq AI" if use_groq else "Local demo rules"
        except Exception as e:
            errors.append(f"{row.review_id}: {e}")
            item=local_extract(row.review_text,float(row.rating))
            method="Local fallback (Groq request failed)"
        if item:
            output.append({"review_id":row.review_id,"hotel_branch":row.hotel_branch,
              "review_date":row.review_date,"rating":row.rating,**item,"analysis_method":method})
        progress.progress(i/len(view))
    status.success("Review analysis completed!")
    st.session_state.results=pd.DataFrame(output)
    if errors:
        st.warning(f"{len(errors)} Groq request(s) failed. Local fallback was used where possible. First error: {errors[0]}")
    st.rerun()

if st.session_state.results is not None:
    result=st.session_state.results
    if result.empty: st.info("No complaints were identified in the selected reviews.")
    else:
        st.success(f"Found {len(result)} complaint(s).")
        x,y,z=st.columns(3)
        x.metric("Complaints",len(result))
        y.metric("High / Critical",int(result.severity.isin(["High","Critical"]).sum()))
        z.metric("Departments",result.department.nunique())
        c1,c2=st.columns(2)
        with c1:
            st.markdown("#### Complaints by Department")
            st.bar_chart(result.department.value_counts())
        with c2:
            st.markdown("#### Complaints by Severity")
            st.bar_chart(result.severity.value_counts().reindex(SEVERITIES,fill_value=0))
        st.markdown("#### Extracted Complaints")
        st.dataframe(result,use_container_width=True,hide_index=True)
        st.download_button("⬇️ Download Complaint Report (CSV)",
          result.to_csv(index=False).encode("utf-8-sig"),
          file_name="hotel_complaint_analysis.csv",mime="text/csv")
        st.markdown("#### Complaint Details")
        for _,item in result.iterrows():
            with st.expander(f"{item.review_id} · {item.department} · {item.severity}"):
                st.write("**Complaint:**",item.complaint)
                st.write("**Supporting evidence:**",item.evidence)
                st.write("**Suggested management response:**",item.management_response)
                st.caption(f"Branch: {item.hotel_branch} | Rating: {item.rating} | Method: {item.analysis_method}")

st.divider()
st.caption("Hotel Review Complaint Extractor | AI-22 | Python • Streamlit • Pandas • Groq. AI-generated findings should be reviewed by hotel management.")
