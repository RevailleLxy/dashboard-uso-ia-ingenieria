import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
import streamlit as st
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn import metrics
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import seaborn as sns


# CONFIGURACIÓN DE LA PÁGINA
st.set_page_config(
    page_title="Uso de la IA",
    page_icon="📊",
    layout="wide"
)


# Se utiliza el nombre completo para el selectbox de la izquierda
# y el corto para el análisis de dispersión
new_column_names = {
     '1. ¿Cuál es tu semestre actual?': '1',
    '2. ¿Cuál es tu turno de clases predominante?': '2',
    '3. ¿Con qué frecuencia utilizas herramientas de IA para tareas de la carrera?': '3',
    '4.  ¿Cuál es tu principal herramienta de IA para tareas de programación/código?': '4',
    '5.  ¿Para cuál de estos fines utilizas la IA con mayor frecuencia?': '5',
    '6. La IA me hace sentir menos motivado para esforzarme en comprender la lógica fundamental de la programación.': '6',
    '7. Siento que la IA reduce mi capacidad para resolver problemas complejos si no tengo acceso a la herramienta.': '7',
    '8. Utilizar la IA me ha ayudado a acelerar mis proyectos y terminar tareas académicas mucho más rápido.': '8',
    '9.  He notado una mejora en la calidad del código que entrego en mis tareas gracias a la revisión y sugerencias de la IA.': '9',
    '10. Cuando un profesor me pide una tarea sin IA, me cuesta más trabajo empezar. ': '10',
    '11. Cuando pido ayuda a una herramienta de IA, me esfuerzo por entender la respuesta antes de usarla en mi tarea.': '11',
    '12.  Generalmente copio y pego las respuestas de la IA sin analizar si son correctas.': '12',
    '13. Siento que aprendo menos cuando uso la IA en lugar de intentar resolver el problema por mi cuenta.' :'13',
    '14.  No considero plagio usar código generado por IA en una tarea si hago pequeñas modificaciones.': '14',
    '15.  La mayoría de mis compañeros utilizan la IA en tareas individuales sin informarlo a los profesores.': '15',
    '16.  Siento que, al usar la IA, estoy faltando al principio de la honestidad académica.': '16',
    '17. Considero aceptable entregar una tarea hecha con IA si entiendo el contenido, aunque no la haya elaborado completamente yo.' : '17',
    '18.  He usado respuestas de la IA sin revisar su veracidad solo para cumplir con la entrega de la tarea.': '18',
    '19. Si generas código con IA, del 100% de ese código, ¿Cuánto modificas?':'19',
    '20. De las respuestas que te da la IA, ¿Con que frecuencia le pides que te explique detalladamente? ' :'20',
    '21.  Si la respuesta de la IA no resuelve tu problema, ¿Vuelves a preguntar o analisas el problema? ':'21'
}

# Usamos los nombres cortos del DF para seleccionar, pero mostramos el nombre completo en el selectbox
    # Para esto, necesitamos un diccionario inverso
reverse_names = {v: k for k, v in new_column_names.items()}

# CARGA DEL ARCHIVO
archivo ='Consecuencias del Uso de IA en Ingeniería en Computación_formato.xlsx'
try:
    df = pd.read_excel(archivo)
    # APLICAR EL RENOMBRADO AQUÍ PARA USAR LOS NOMBRES CORTOS EN EL CÓDIGO 
    df.rename(columns=new_column_names, inplace=True)
    st.success("Datos cargados exitosamente.")
except Exception as e:
    st.error(f"Error al cargar o renombrar los datos: {e}")
    st.stop()


# TITULO PRINCIPAL Y ESTRUCTURA DE NAVEGACIÓN
st.title("🧠Uso de la Inteligencia Artificial en Ingeniería en Computación")
st.markdown("___")

st.sidebar.title("Navegación")
opciones = st.sidebar.radio(
    'Selecciona el Tipo de Análisis', 
    options=['Análisis Descriptivo','Análisis Comparativo',
             'Modelo de clasificación']
)


#  ANÁLISIS DESCRIPTIVO

if opciones == 'Análisis Descriptivo':
    st.header("Sección 1: Análisis Descriptivo (Individual por Pregunta)")
    st.markdown("Esta sección muestra la distribución de respuestas (Gráficos) y las métricas estadísticas para la pregunta seleccionada.")

    # Usamos los nombres cortos del DF para seleccionar, 
    # pero mostramos el nombre completo en el selectbox
    preguntas_a_mostrar = list(df.columns)
    
    # Creamos un selectbox que muestra
    # el nombre completo pero devuelve la clave corta
    pregunta_corta = st.sidebar.selectbox(
        "Selecciona la pregunta:",
        options=preguntas_a_mostrar,
        format_func=lambda x: reverse_names.get(x, x)
    )
    st.sidebar.markdown("---")
    
    # Mostrar el nombre completo de la pregunta en el título
    nombre_completo = reverse_names.get(pregunta_corta, pregunta_corta)
    st.subheader(f"Pregunta {nombre_completo}")

    # --- CONTENEDOR DE GRÁFICOS (Fila 1) ---
    with st.container():
        col1, col2 = st.columns(2)

        conteo_data = df[pregunta_corta].value_counts().reset_index()
        conteo_data.columns = ["Respuesta", "Frecuencia"]
        
        # 1. Gráfico de Barras (col1)
        with col1:
            st.subheader("Frecuencia Absoluta")
            fig_barras = px.bar(
                conteo_data,
                x="Respuesta",
                y="Frecuencia",
                color="Respuesta",
                text_auto=True,
                title="Conteo de Respuestas"
            )
            # Intentar ordenar el eje X si es numérico (Likert)
            if pregunta_corta in [str(i) for i in range(6, 18)]:
                 fig_barras.update_xaxes(categoryorder='array', categoryarray=[1, 2, 3, 4, 5])
                
            st.plotly_chart(fig_barras, use_container_width=True)

        # 2. Gráfico de Pastel (col2)
        with col2:
            st.subheader("Distribución Porcentual")
            fig_pastel = px.pie(
                conteo_data,
                names="Respuesta",
                values="Frecuencia",
                title="Porcentaje de Respuestas",
                hole=0.3
            )
            fig_pastel.update_traces(textinfo='percent+label')
            st.plotly_chart(fig_pastel, use_container_width=True)

    st.markdown("---")
    
    # --- MÉTRICAS Y FRECUENCIAS (Fila 2 - Columna Única) ---
    st.subheader("Estadísticas Descriptivas y Frecuencia Completa")
    
    # Intentar convertir a numérico para cálculo (esencial para Likert)
    series_data = pd.to_numeric(df[pregunta_corta], errors='coerce').dropna()
    
    # Columna única para la tabla de métricas/frecuencias
    col_metrics = st.columns(1)[0]
    
    with col_metrics:
        # 1. Calcular métricas SOLO si es una pregunta Likert (Q6-Q17)
        if not series_data.empty and pregunta_corta in [str(i) for i in range(6, 18)]:
            
            st.caption("Métricas calculadas para la escala Likert (1 a 5).")
            
            # Calcular las métricas
            media = series_data.mean()
            mediana = series_data.median()
            moda_val = series_data.mode()
            moda = moda_val.iloc[0] if not moda_val.empty else 'N/A'
            varianza = series_data.var()
            desviacion = series_data.std()
            
            # Crear DataFrame de Métricas
            data_metrics = {
                "Métrica": ["Media", "Mediana", "Moda", "Varianza", "Desviación Estándar", "N (Conteo Válido)"],
                "Valor": [
                    f"{media:.2f}",
                    f"{mediana:.2f}",
                    f"{moda}",
                    f"{varianza:.2f}",
                    f"{desviacion:.2f}",
                    f"{len(series_data)}"
                ]
            }
            df_metrics = pd.DataFrame(data_metrics)
            
            # Mostrar tabla
            st.dataframe(df_metrics.set_index('Métrica'), use_container_width=True)

       # --- EVALUACIÓN Y MENSAJE DE CONSENSO ---
            if desviacion <= 0.9:
                st.success(f"**ALTO CONSENSO:** La desviación estándar ($\sigma={desviacion:.2f}$) es muy baja. Existe una fuerte coincidencia de opiniones en la muestra.")
            elif desviacion <= 1.5:
                st.info(f"**CONSENSO MODERADO:** La desviación estándar ($\sigma={desviacion:.2f}$) es moderada. Hay una tendencia central clara, pero con cierta dispersión de opiniones.")
            else:
                st.warning(f"**BAJO CONSENSO:** La desviación estándar ($\sigma={desviacion:.2f}$) es alta. Las opiniones están muy dispersas o polarizadas. La media puede no ser totalmente representativa.")

        else:
            st.caption("Esta pregunta es categórica/ordinal y no de escala Likert (1-5). Se muestra la tabla de frecuencias completa.")
            st.dataframe(conteo_data.set_index('Respuesta'), use_container_width=True)
    

#  ANÁLISIS COMPARATIVO
elif opciones == 'Análisis Comparativo':
    st.header("Sección 2: Análisis Comparativo (Segmentación por Variables)")
    st.markdown("Compara la **distribución** de las percepciones (respuestas Likert) entre diferentes grupos de usuarios.")

    # Variables de Segmentación (Categóricas/Ordinales que definen grupos)
    variables_segmentacion = {
        '1': '1. Semestre Actual', 
        '4': '4. Herramienta Principal de IA',
        '3': '3. Frecuencia de Uso',
        '2': '2. Turno de Clases',
        '5': '5. Fines de Uso'
    }
    
    # Preguntas Likert (Cuantitativas: 6 a 17, variables cuya distribución se analiza)
    preguntas_likert_corta = [col for col in df.columns if col in [str(i) for i in range(6, 18)]]
    
    # Lógica de la barra lateral para filtros de segmentación
    st.sidebar.header("Filtros de Segmentación")
    
    eje_x_segmentacion = st.sidebar.selectbox(
        "Variable de Segmentación (Eje X - Grupos):",
        options=list(variables_segmentacion.keys()),
        format_func=lambda x: variables_segmentacion[x] # Mostrar el nombre largo
    )

    eje_y_likert = st.sidebar.selectbox(
        "Variable de Percepción (Eje Y - Likert):",
        options=preguntas_likert_corta,
        format_func=lambda x: f"Q{x}: {reverse_names.get(x, x)}" # Mostrar nombre de pregunta
    )
    st.sidebar.markdown("---")

    nombre_segmentacion = variables_segmentacion.get(eje_x_segmentacion, eje_x_segmentacion)
    nombre_percepcion = reverse_names.get(eje_y_likert, eje_y_likert)

    st.subheader(f"Distribución de Respuestas para Q{eje_y_likert} por {nombre_segmentacion}")

    try:
        # Asegurarse de que la variable Likert sea numérica
        df_clean = df.copy()
        df_clean[eje_y_likert] = pd.to_numeric(df_clean[eje_y_likert], errors='coerce')
        df_clean = df_clean.dropna(subset=[eje_y_likert, eje_x_segmentacion])

       # --- CONTENEDOR DE GRÁFICOS (Fila 1) ---
        col_box, col_violin = st.columns(2)
        
        # 2. BOX PLOT (col_box)
        with col_box:
            st.subheader("Gráfico de Caja y Bigotes")
            fig_box = px.box(
                df_clean,
                x=eje_x_segmentacion,
                y=eje_y_likert,
                color=eje_x_segmentacion,
                title="Tendencia Central y Consenso",
                template="plotly_white",
                notched=True
            )
            fig_box.update_yaxes(range=[0.5, 5.5], tickvals=[1, 2, 3, 4, 5], title="Escala Likert (1 a 5)")
            st.plotly_chart(fig_box, use_container_width=True)
            st.caption("La línea central es la mediana. Muescas solapadas indican que las medianas no son estadísticamente diferentes.")

        # 3. VIOLIN PLOT (col_violin)
        with col_violin:
            st.subheader("Gráfico de Violín")
            fig_violin = px.violin(
                df_clean,
                x=eje_x_segmentacion,
                y=eje_y_likert,
                color=eje_x_segmentacion,
                title="Forma de la Distribución",
                template="plotly_white",
                box=True, # Mostrar el box plot dentro del violín
                points="all" # Mostrar todos los puntos (jitter)
            )
            fig_violin.update_yaxes(range=[0.5, 5.5], tickvals=[1, 2, 3, 4, 5], title="Escala Likert (1 a 5)")
            st.plotly_chart(fig_violin, use_container_width=True)
            st.caption("La forma (ancho) del violín muestra la densidad y moda de las respuestas por grupo.")
            
        st.markdown("---")

        # 4. ESTADÍSTICAS DESCRIPTIVAS POR GRUPO
        st.subheader("Estadísticas Clave por Grupo")

        # Agrupar y calcular las métricas
        estadisticas_grupo = df_clean.groupby(eje_x_segmentacion)[eje_y_likert].agg(
            Media='mean',
            Mediana='median',
            Moda=lambda x: x.mode()[0] if not x.mode().empty else 'N/A',
            Desviacion_Estandar='std',
            Conteo='count'
        ).reset_index()

        # Renombrar la columna del eje X para claridad
        estadisticas_grupo.rename(columns={eje_x_segmentacion: nombre_segmentacion}, inplace=True)
        
        # Formatear los valores
        columnas_formatear = ['Media', 'Mediana', 'Desviacion_Estandar']
        for col in columnas_formatear:
            estadisticas_grupo[col] = estadisticas_grupo[col].round(2)

        st.dataframe(estadisticas_grupo, use_container_width=True)
        st.caption(f"La **Mediana** (valor central) y la **Desviación Estándar** (consenso) son los indicadores más importantes al comparar grupos Likert.")

    except Exception as e:
        st.error(f"No se pudo generar el análisis comparativo. Por favor, verifique que las columnas Q{eje_y_likert} y Q{eje_x_segmentacion} tengan datos válidos. Detalles: {e}")


#                            ANÁLISIS CLASIFICACIÓN
elif opciones == 'Modelo de clasificación':
    st.header("Sección 3: Modelo de Clasificación (Árboles de decisión y Matríz de confusión)")
    st.info("Obtiene las clasificaciones por promedio de acuerdo al diagnostico.")

    variables_aelegir = {
        '1': '1. Tipo de usuario', 
        '2': '2. Riesgo de aprendizaje',
        '3': '3. Tipos de IA y su uso',
        '4': '4. Riesgo de automatización total'
    }
    
    seleccion = st.sidebar.selectbox(
        "Clasificaciones (Árboles y Matríz de confusión):",
        options=list(variables_aelegir.keys()),
        format_func=lambda x: variables_aelegir[x] 
    )
    if seleccion == "1":
        st.subheader("🌳 Clasificación con Árbol de Decisión")

        # === Cargar el dataset ===
        df = pd.read_excel(archivo)
        df.columns = df.columns.str.strip().str.lower()

        #Seleccionar columnas
        columnas_deseadas = ['semestre', 'usoia', 'dependencia', 'habilidad', 'etica', 'analisis']
        X = df[[col for col in columnas_deseadas if col in df.columns]]

        # Variable objetivo
        y = df['tipodeusuario']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Entrenar
        clf = DecisionTreeClassifier(random_state=42)
        clf.fit(X_train, y_train)

        accuracy = clf.score(X_test, y_test)
        scores = cross_val_score(clf, X, y, cv=5)

        st.metric("Precisión del modelo", f"{accuracy:.2f}")
        st.write(f"**Precisión validación cruzada:** {scores.mean():.2f} ± {scores.std() * 2:.2f}")

        #//
        from sklearn.tree import export_graphviz
        dot_data = export_graphviz(
            clf,
            out_file=None,
            filled=True,
            feature_names=X.columns,
            class_names=clf.classes_
        )
        st.write("### Árbol de Decisión (versión Graphviz)")
        st.graphviz_chart(dot_data)


        # Medidor de precision 

        st.write("### 🎯 Medidor de precisión del modelo")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=accuracy * 100,
            title={'text': "Precisión del modelo (%)"},
            gauge={'axis': {'range': [0, 100]}}
        ))
        st.plotly_chart(fig, use_container_width=True)


        # Barras o controles
        st.write("### 🎚️ Ajusta tus variables y observa la predicción")

        semestre = st.slider("Semestre", float(X['semestre'].min()), float(X['semestre'].max()), float(X['semestre'].mean()))
        usoia = st.slider("Uso IA", float(X['usoia'].min()), float(X['usoia'].max()), float(X['usoia'].mean()))
        dependencia = st.slider("Dependencia", float(X['dependencia'].min()), float(X['dependencia'].max()), float(X['dependencia'].mean()))
        habilidad = st.slider("Habilidad", float(X['habilidad'].min()), float(X['habilidad'].max()), float(X['habilidad'].mean()))
        etica = st.slider("Ética", float(X['etica'].min()), float(X['etica'].max()), float(X['etica'].mean()))
        analisis = st.slider("Análisis", float(X['analisis'].min()), float(X['analisis'].max()), float(X['analisis'].mean()))

        nuevos_datos = pd.DataFrame({
            'semestre': [semestre],
            'usoia': [usoia],
            'dependencia': [dependencia],
            'habilidad': [habilidad],
            'etica': [etica],
            'analisis': [analisis]
        })

        prediccion = clf.predict(nuevos_datos)
        probas = clf.predict_proba(nuevos_datos)[0]

        st.metric("Predicción de tipo de usuario", prediccion[0])

        # Grafica
        st.write("### 📊 Probabilidad de cada tipo de usuario")
        prob_df = pd.DataFrame({
            'Clase': clf.classes_,
            'Probabilidad': probas
        }).sort_values(by='Probabilidad', ascending=False)

        st.bar_chart(prob_df.set_index('Clase'))

    elif seleccion == "2":
        

        st.subheader("Diagnostico: Riesgo de Aprendizaje")
        df = pd.read_excel(archivo)

        columnas_deseadas = ["esfuerzo1", "analisis1", "motivacion1", "riesgo"]
        df = df[columnas_deseadas]

        st.write("### 📊 Información del Modelo")
        st.write(f"- **Número de clases:** Alto, Moderado y Bajo ({df.shape[1]-1})")
        st.write(f"- **Variables a considerar:** Esfuerzo, Analisis y Motivación")
        st.write(f"- **Entrenamiento:** 80%")
        st.write(f"- **Pruebas:** 20%")
        

        X = df[["esfuerzo1", "analisis1", "motivacion1"]]
        y = df["riesgo"].astype("category").cat.codes  # convierte etiquetas a números


        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Entrenar modelo
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        # Predicciones
        y_pred = model.predict(X_test)

        # Calcular metriccas
        cm = confusion_matrix(y_test, y_pred)
        Accuracy = metrics.accuracy_score(y_test, y_pred)
        Precision = metrics.precision_score(y_test, y_pred, average="weighted")
        Recall = metrics.recall_score(y_test, y_pred, average="weighted")
        F1 = metrics.f1_score(y_test, y_pred, average="weighted")
        #mostrar las metricas
        st.write("### 📈 Resultados del Modelo")
        col1, col2, col3 = st.columns(3)
        col1.metric("Precisión", f"{Accuracy:.2f}")
        col2.metric("Exactitud (Precision)", f"{Precision:.2f}")
        col3.metric("Sensibilidad (Recall)", f"{Recall:.2f}")
        st.metric("F1 Score", f"{F1:.2f}")

        st.write("### Interpretación de los resultados")
        st.write(f"- **Precisión:** Porcentaje total de predicciones")
        st.write(f"- **Exactitud (Precisión):** De todos los casos que el modelo predijo como positivos, ¿cuántos realmente eran positivos?")
        st.write(f"- **Sensibilidad:** Mide qué tanto se le escapan los positivos.")
        st.write(f"- **F1 Score:** Es el promedio armónico entre precisión y sensibilidad.")


        #///
        st.write("**Matriz de Confusión (valores):**")
        etiquetas = ["Alto", "Moderado", "Bajo"]

        st.markdown("### 🔷 Matriz de Confusión")

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="RdYlGn_r",
            xticklabels=etiquetas,
            yticklabels=etiquetas,
            linewidths=1,
            linecolor='white',
            cbar=False
        )

        ax.set_xlabel("Clase Verdadera", fontsize=12, color="#7CB342")
        ax.set_ylabel("Clase Predicha", fontsize=12, color="#EF5350")
        ax.set_title("Matriz de Confusión", fontsize=14, weight="bold", pad=10)
        plt.tight_layout()

        st.pyplot(fig)

        # Sección interactiva para ajustar variables ===
        st.write("### ⚙️ Ajusta las variables para probar el modelo")

        # Barras basados en los rangos del dataset
        esfuerzo_val = st.slider("Esfuerzo", float(df["esfuerzo1"].min()), float(df["esfuerzo1"].max()), float(df["esfuerzo1"].mean()))
        analisis_val = st.slider("Análisis", float(df["analisis1"].min()), float(df["analisis1"].max()), float(df["analisis1"].mean()))
        motivacion_val = st.slider("Motivación", float(df["motivacion1"].min()), float(df["motivacion1"].max()), float(df["motivacion1"].mean()))

        # Crear un DataFrame 
        nueva_muestra = pd.DataFrame([[esfuerzo_val, analisis_val, motivacion_val]], columns=["esfuerzo1", "analisis1", "motivacion1"])

        # Hacer predicción
        prediccion = model.predict(nueva_muestra)[0]
        probabilidades = model.predict_proba(nueva_muestra)[0]

        # Mostrar resultados
        st.write("### 🔮 Predicción para los valores seleccionados:")
        st.success(f"**Clase Predicha:** {prediccion}")

        #Gráfico de probabilidades
        st.write("### 📉 Probabilidad de cada clase")
        clases_legibles = ["Alto" if c == 0 else "Moderado" if c == 1 else "Bajo" for c in model.classes_]
        fig2 = go.Figure(data=[
        go.Bar(
        x=clases_legibles,
        y=probabilidades,
        text=[f"{p:.2f}" for p in probabilidades],
        textposition='outside',
        marker_color=['#FF4B4B', '#FFA500', '#00C851'] 
            )
            ])

        fig2.update_layout(
        title="Distribución de Probabilidades",
        xaxis_title="Clases",
        yaxis_title="Probabilidad",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1]),
        )

        st.plotly_chart(fig2, use_container_width=True)


        
    elif seleccion == "3":
        st.subheader("🌲 Clasificación con Random Forest")
        df = pd.read_excel(archivo)

        # Columnas 
        columnas_deseadas = ["motivacion2", "esfuerzo2", "analisis2", "riesgodeA"]
        df = df[columnas_deseadas]

        #Información general
        st.write("### 📊 Información General del Dataset")
        st.write("### 📊 Información del Modelo")
        st.write(f"- **Número de clases:** Alto, Medio y Bajo ({df.shape[1]-1})")
        st.write(f"- **Variables a considerar:** Motivación, Esfuerzo y Analisis")
        st.write(f"- **Entrenamiento:** 70%")
        st.write(f"- **Pruebas:** 30%")

        X = df[["motivacion2", "esfuerzo2", "analisis2"]]
        y = df["riesgodeA"].astype("category").cat.codes  # convierte etiquetas a números

        # Div datos 
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # Entrenar modelo
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        #Predicion
        y_pred = model.predict(X_test)

        # Calcular metricas
        cm = confusion_matrix(y_test, y_pred)
        Accuracy = metrics.accuracy_score(y_test, y_pred)
        Precision = metrics.precision_score(y_test, y_pred, average="weighted")
        Recall = metrics.recall_score(y_test, y_pred, average="weighted")
        F1 = metrics.f1_score(y_test, y_pred, average="weighted")

        # Mostrar mtricas
        st.write("### 📈 Resultados del Modelo")
        col1, col2, col3 = st.columns(3)
        col1.metric("Precisión", f"{Accuracy:.2f}")
        col2.metric("Exactitud (Precision)", f"{Precision:.2f}")
        col3.metric("Sensibilidad (Recall)", f"{Recall:.2f}")
        st.metric("F1 Score", f"{F1:.2f}")

        st.write("### Interpretación de los resultados")
        st.write(f"- **Precisión:** Porcentaje total de predicciones")
        st.write(f"- **Exactitud (Precisión):** De todos los casos que el modelo predijo como positivos, ¿cuántos realmente eran positivos?")
        st.write(f"- **Sensibilidad:** Mide qué tanto se le escapan los positivos.")
        st.write(f"- **F1 Score:** Es el promedio armónico entre precisión y sensibilidad.")

        #/// 
        st.write("**Matriz de Confusión (valores):**")
        etiquetas = ["Alto", "Medio", "Bajo"]

        st.markdown("### 🔷 Matriz de Confusión")

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="RdYlGn_r",  
            xticklabels=etiquetas,
            yticklabels=etiquetas,
            linewidths=1,
            linecolor='white',
            cbar=False
        )

        ax.set_xlabel("Clase Verdadera", fontsize=12, color="#7CB342")
        ax.set_ylabel("Clase Predicha", fontsize=12, color="#EF5350")
        ax.set_title("Matriz de Confusión", fontsize=14, weight="bold", pad=10)
        plt.tight_layout()

        st.pyplot(fig)


        # === ⚙️ Ajuste interactivo de variables ===
        st.write("### ⚙️ Ajusta las variables para probar el modelo")

        # Sliders según los rangos del dataset
        motivacion_val = st.slider("Motivación", float(df["motivacion2"].min()), float(df["motivacion2"].max()), float(df["motivacion2"].mean()))
        esfuerzo_val = st.slider("Esfuerzo", float(df["esfuerzo2"].min()), float(df["esfuerzo2"].max()), float(df["esfuerzo2"].mean()))
        analisis_val = st.slider("Análisis", float(df["analisis2"].min()), float(df["analisis2"].max()), float(df["analisis2"].mean()))

        # Crear muestra nueva
        nueva_muestra = pd.DataFrame([[motivacion_val, esfuerzo_val, analisis_val]], columns=["motivacion2", "esfuerzo2", "analisis2"])

        # Predicción y probabilidades
        prediccion = model.predict(nueva_muestra)[0]
        probabilidades = model.predict_proba(nueva_muestra)[0]

        # Mostrar resultados
        st.write("### 🔮 Predicción para los valores seleccionados:")

        st.write("### 📉 Probabilidad de cada clase")
        clases_legibles = ["Alto" if c == 0 else "Medio" if c == 1 else "Bajo" for c in model.classes_]
        fig2 = go.Figure(data=[
        go.Bar(
        x=clases_legibles,
        y=probabilidades,
        text=[f"{p:.2f}" for p in probabilidades],
        textposition='outside',
        marker_color=['#FF4B4B', '#FFA500', '#00C851']
            )
            ])

        fig2.update_layout(
        title="Distribución de Probabilidades",
        xaxis_title="Clases",
        yaxis_title="Probabilidad",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 1]),
        )

        st.plotly_chart(fig2, use_container_width=True)

    elif seleccion == "4":
        st.subheader("🤖 Clasificación del Uso de IA (Árbol de Decisión)")

        st.subheader("🌳 Clasificación con Árbol de Decisión")

        df = pd.read_excel(archivo)

        # Limpiar columnas
        df.columns = df.columns.str.strip().str.lower()

        # Seleccionar columnas 
        columnas_deseadas = ['noia', 'para']
        X = df[[col for col in columnas_deseadas if col in df.columns]]

        # Variable objetivo
        y = df['clasificacion']
        from sklearn.preprocessing import LabelEncoder

        X_encoded = X.copy()
        for col in X_encoded.columns:
            if X_encoded[col].dtype == "object":
                le = LabelEncoder()
                X_encoded[col] = le.fit_transform(X_encoded[col])

        if y.dtype == "object":
            y_le = LabelEncoder()
            y_encoded = y_le.fit_transform(y)
        else:
            y_encoded = y

        X_train, X_test, y_train, y_test = train_test_split(X_encoded, y_encoded, test_size=0.2, random_state=42)

        #Entrenar modelo
        clf = DecisionTreeClassifier(random_state=42)
        clf.fit(X_train, y_train)

        # Evalua columnas
        accuracy = clf.score(X_test, y_test)
        scores = cross_val_score(clf, X_encoded, y_encoded, cv=5)

        st.metric("Precisión del modelo", f"{accuracy:.2f}")
        st.write(f"**Precisión validación cruzada:** {scores.mean():.2f} ± {scores.std() * 2:.2f}")

        st.write("### 🎯 Medidor de precisión del modelo")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=accuracy * 100,
            title={'text': "Precisión del modelo (%)"},
            gauge={'axis': {'range': [0, 100]}}
        ))
        st.plotly_chart(fig, use_container_width=True)

        # Arbol de desicion
        from sklearn.tree import export_graphviz
        dot_data = export_graphviz(
            clf,
            out_file=None,
            filled=True,
            feature_names=X.columns,
            class_names=[str(c) for c in np.unique(y)],
        )
        st.write("### Árbol de Decisión (versión Graphviz)")
        st.graphviz_chart(dot_data)


        st.write("### 📈 Porcentaje de uso de cada IA según el dataset")
        st.write("### Interpretación de la tabla")
        datos = {
            "IA": ["Copilot", "ChatGPT", "Gemini", "Deepseek", "No Utilizo"],
            "Valor IA": [1, 2, 3, 4, 0],
            "Uso": [
                "Generación de código desde cero",
                "Depuración y revisión de errores en código propio",
                "Obtener explicaciones teóricas y conceptos",
                "Resumen de documentación",
                "No Utilizo"
            ],
            "Valor Uso": [1, 2, 3, 4, 0]
        }

        tabla_equivalencias = pd.DataFrame(datos)

        # Mostrar la tabla
        st.table(tabla_equivalencias)



        if 'noia' in df.columns and 'para' in df.columns:

            reemplazos_ia = {
                '1':'Copilot',
                '2':'Chatgp',
                '3':'Gemini',
                '4':'Deepseek',
                '0':'No Utilizo'
            }

            reemplazos_uso = {
                '1':'Generación de código desde cero',
                '2':'Depuración y revisión de errores en código propio',
                '3':'Obtener explicaciones teóricas y conceptos',
                '4':'Resumen de documentación',
                '0':'No Utilizo'
            }

            df['noia'] = df['noia'].replace(reemplazos_ia)
            df['para'] = df['para'].replace(reemplazos_uso)

            # Agrupar y calcular porcentajes
            resumen = (
                df.groupby(['noia', 'para'])
                .size()
                .reset_index(name='conteo')
            )
            total = resumen['conteo'].sum()
            resumen['porcentaje'] = (resumen['conteo'] / total * 100).round(2)

            # Renombrar columnas finales
            resumen = resumen.rename(columns={
                'noia': 'IA',
                'para': 'Uso', 
                'porcentaje': 'Porcentaje (%)'
            })
            
            st.dataframe(resumen[['IA', 'Uso', 'Porcentaje (%)']], use_container_width=True)

        else:
            st.warning("El dataset no contiene las columnas 'noia' y 'para'.")