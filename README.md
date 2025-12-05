# Minería de Datos: trabajo final
- Autor: Javier Arambarri Calvo
- Asignatura: Minería de Datos
- Máster: Ingeniería de Sistemas y Control
- Universidad: UCM y UNED - España
- Curso: 2025-2026

Este repositorio recoge el trabajo final de la asignatura citada.

``MD_TrabajoFinal_JavierArambarriCalvo-signed.pdf`` es la memoria del trabajo final.

``notebook.ipynb`` es el notebook de Python con el que se ha trabajado.

``gui.py`` es la interfaz gráfica, que utiliza el resto de fichero Python como backend.

## Ejecutar interfaz gráfica

1. **Crear entorno virtual**  
   Con conda:  
   ```bash
   conda create -n md python=3.13
   conda activate md
   ```

2. Instalar dependencias:
    ```bash
    pip install -r requirements.txt
    ```

3. Ejecutar la GUI:
    ```bash
    python3 gui.py
    ```
    
## Ejecutar notebook
Utilizar el mismo entorno virtual creado.