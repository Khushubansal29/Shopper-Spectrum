from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
st.set_page_config(page_title='Shopper Spectrum',page_icon='🛒',layout='wide')
BASE=Path(__file__).resolve().parent
@st.cache_resource
def load():
    return (joblib.load(BASE/'models/segmentation.joblib'),joblib.load(BASE/'models/recommendations.joblib'))
st.title('🛒 Shopper Spectrum')
st.caption('Customer intelligence • Product discovery')
try: seg,rec=load()
except FileNotFoundError:
    st.error('Run every cell of Shopper_Spectrum.ipynb first.'); st.stop()
page=st.sidebar.radio('Navigate',['Home','Customer Segmentation','Product Recommendations'])
if page=='Home':
    a,b,c=st.columns(3)
    a.metric('Customers',int(seg['profile'].Customers.sum())); b.metric('Products',len(rec['products'])); c.metric('Segments',len(seg['labels']))
    st.subheader('Customer segment overview'); st.bar_chart(seg['profile'].Customers); st.dataframe(seg['profile'].round(2)); st.subheader('Clustering evaluation'); st.dataframe(seg['scores'])
elif page=='Customer Segmentation':
    st.subheader('Predict customer segment')
    r=st.number_input('Recency (days)',min_value=0,value=30)
    f=st.number_input('Frequency (distinct purchases)',min_value=1,value=5)
    m=st.number_input('Monetary (total spend)',min_value=0.01,value=500.0)
    if st.button('Predict Cluster',type='primary'):
        x=pd.DataFrame([[r,f,m]],columns=['Recency','Frequency','Monetary'])
        k=int(seg['model'].predict(seg['scaler'].transform(np.log1p(x)))[0]); label=seg['labels'][k]
        st.success(f'Customer segment: {label}')
        st.write({'High-Value':'Offer loyalty rewards.','Regular':'Encourage cross-selling.','Occasional':'Offer repeat-purchase incentives.','At-Risk':'Consider a reactivation campaign.'}[label])
else:
    st.subheader('Discover similar products')
    products=rec['products']; query=st.text_input('Enter Product Name')
    matches=[x for x in products if query.strip().upper() in x]
    if not matches: st.warning('No matching product. Try another name.')
    else:
        name=st.selectbox('Select matching product',matches)
        if st.button('Get Recommendations',type='primary'):
            i=products.get_loc(name); d,j=rec['neighbors'].kneighbors(rec['matrix'][i],n_neighbors=min(6,len(products)))
            rows=[(products[b],float(1-a)) for a,b in zip(d[0],j[0]) if b!=i and 1-a>1e-10][:5]
            for rank,(product,score) in enumerate(rows,1):
                with st.container(border=True):
                    st.markdown(f'**{rank}. {product}**'); st.caption(f'Cosine similarity: {score:.3f}')
            if len(rows)<5: st.info('Fewer than five products have positive similarity.')
