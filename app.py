from flask import Flask, render_template, request
from modelo import modelo as md
import pandas as pd
import time

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/', methods=['POST'])
def procesar_csv():
    print(f"BUENAS")
    csv_file = request.files['file']
    df = pd.read_csv(csv_file)
    
    print(f"Inicio: {time.time()}")
    # Ahora tenés el DataFrame `df` cargado y podés continuar
    synthetic_dataset = md.generar_datos_sinteticos(df, "20")
    print(f"Fin: {time.time()}")
    tabla_preview = synthetic_dataset.head(20).to_dict(orient='records')

    return render_template('index.html', preview=tabla_preview)

if __name__ == '__main__':
    app.run(debug=True)
