import streamlit as st
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title='Prediksi Kebutuhan Aplikasi Pengaturan Waktu', page_icon='📱', layout='centered')
st.title('Prediksi Kebutuhan Aplikasi Pengaturan Waktu')
st.write('Aplikasi demonstrasi klasifikasi berdasarkan dataset Survei Media Sosial. Hasil prediksi merupakan estimasi model, bukan penilaian atau diagnosis terhadap seseorang.')

@st.cache_resource
def load_model_and_data():
    data = pd.read_csv('Survei_Medsos.csv')
    target = 'Butuh_Aplikasi'
    X = data.drop(columns=[target])
    y = data[target]
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(exclude=['object']).columns.tolist()
    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    prep = ColumnTransformer([
        ('num', numeric_pipe, num_cols),
        ('cat', categorical_pipe, cat_cols)
    ])
    model = Pipeline([
        ('preprocessor', prep),
        ('model', RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            max_features='sqrt',
            min_samples_leaf=1,
            min_samples_split=5,
            random_state=42
        ))
    ])
    model.fit(X, y)
    return data, model, cat_cols, num_cols

try:
    data, model, cat_cols, num_cols = load_model_and_data()
except Exception as e:
    st.error('Data atau model gagal dimuat. Pastikan Survei_Medsos.csv berada di repository yang sama dengan app.py.')
    st.exception(e)
    st.stop()

st.caption(f'Model: Random Forest hasil tuning | Data pelatihan: {len(data)} responden')
st.subheader('Masukkan karakteristik responden')
st.info('Pilih jawaban sesuai kategori yang tersedia. Untuk pertanyaan skala 1–5, gunakan nilai sesuai kuesioner asli.')

with st.form('prediction_form'):
    c1, c2 = st.columns(2)
    inputs = {}
    # Categorical features
    for i, col in enumerate(cat_cols):
        target_col = c1 if i % 2 == 0 else c2
        vals = sorted(data[col].dropna().astype(str).unique().tolist())
        if data[col].isna().any() and 'Tidak diketahui' not in vals:
            vals.append('Tidak diketahui')
        inputs[col] = target_col.selectbox(col.replace('_', ' '), vals)
    # Numeric features; observed values in this dataset use a 1-5 scale.
    st.markdown('**Pertanyaan skala penilaian**')
    for col in num_cols:
        vals = pd.to_numeric(data[col], errors='coerce').dropna()
        lo = int(vals.min()) if len(vals) else 1
        hi = int(vals.max()) if len(vals) else 5
        default = int(round(vals.median())) if len(vals) else 3
        inputs[col] = st.slider(col.replace('_', ' '), min_value=lo, max_value=hi, value=default, step=1)
    submitted = st.form_submit_button('Prediksi kebutuhan aplikasi', type='primary', use_container_width=True)

if submitted:
    row = pd.DataFrame([inputs], columns=data.drop(columns=['Butuh_Aplikasi']).columns)
    for col in num_cols:
        row[col] = pd.to_numeric(row[col], errors='coerce')
    prediction = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]
    classes = list(model.classes_)
    confidence = float(probabilities[classes.index(prediction)]) * 100
    st.subheader('Hasil prediksi')
    if prediction == 'Ya':
        st.success('Prediksi model: responden membutuhkan aplikasi pengaturan waktu.')
    else:
        st.info('Prediksi model: responden diprediksi belum membutuhkan aplikasi pengaturan waktu.')
    st.metric('Tingkat keyakinan model', f'{confidence:.1f}%')
    st.caption('Persentase ini adalah probabilitas keluaran model, bukan jaminan bahwa prediksi selalu benar.')
    with st.expander('Lihat data yang dikirim ke model'):
        st.dataframe(row, use_container_width=True)

with st.expander('Tentang dataset dan model'):
    st.write('Dataset berisi 118 baris dan 17 kolom, termasuk kolom target Butuh_Aplikasi. Model yang digunakan adalah Random Forest dengan parameter hasil pencarian GridSearchCV pada data latih.')
    st.write('Pada evaluasi hold-out 20% (24 data uji), model tuned memperoleh accuracy 70,83% dan macro F1-score 0,6951. Hasil dapat berubah bila pembagian data atau dataset berubah.')
