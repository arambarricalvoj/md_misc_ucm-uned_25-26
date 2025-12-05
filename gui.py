import tkinter as tk
from tkinter import filedialog, messagebox
from lectura import cargar_senales
from preprocesado import escalar_senales, normalizar_senales, reducir_senales
from clustering import construir_X, clasificar

def actualizar_metrica():
    if metrica_var.get() == "correlation":
        normalizacion_var.set(True)
        check_normalizacion.config(state="disabled")
    else:
        normalizacion_var.set(False)
        check_normalizacion.config(state="normal")

def actualizar_algoritmo(*args):
    # --- Ocultar todos los widgets específicos ---
    frame_k.pack_forget()
    frame_linkage.pack_forget()
    frame_corr.pack_forget()

    if algoritmo_var.get() == "batchelor-wilkins":
        metrica_var.set("correlation")
        normalizacion_var.set(True)
        check_normalizacion.config(state="disabled")
        for rb in metrica_radiobuttons:
            rb.config(state="disabled")
        frame_corr.pack(pady=5, fill="x")
    else:
        check_normalizacion.config(state="normal")
        for rb in metrica_radiobuttons:
            rb.config(state="normal")

        if algoritmo_var.get() in ["kmeans", "kmedoids"]:
            frame_k.pack(pady=5, fill="x")
        elif algoritmo_var.get() == "jerarquico":
            frame_k.pack(pady=5, fill="x")
            frame_linkage.pack(pady=5, fill="x")
    

def seleccionar_ruta():
    ruta = filedialog.askdirectory()
    ruta_var.set(ruta)

def seleccionar_ruta_salida():
    ruta = filedialog.askdirectory()
    ruta_salida_var.set(ruta)

def seleccionar_senal(senales_dict):
    ventana = tk.Toplevel(root)
    ventana.title("Selecciona la señal a clusterizar")
    ventana.geometry("300x300")

    tk.Label(ventana, text="Señales disponibles:").pack()
    lista = tk.Listbox(ventana, selectmode="single")
    lista.pack(fill="both", expand=True)

    for senal in senales_dict.keys():
        lista.insert(tk.END, senal)

    seleccion_var = tk.StringVar()

    def confirmar():
        seleccion = lista.get(tk.ACTIVE)
        seleccion_var.set(seleccion)
        ventana.destroy()

    tk.Button(ventana, text="Confirmar", command=confirmar).pack()
    ventana.wait_window()
    return seleccion_var.get()

def ejecutar():
    ruta_in = ruta_var.get()
    ruta_out = ruta_salida_var.get()
    algoritmo = algoritmo_var.get()
    reduccion = reduccion_var.get()
    nivel = nivel_var.get()
    metrica = metrica_var.get()
    normalizacion = normalizacion_var.get()
    escalado = escalado_var.get()
    k = k_var.get()
    linkage_method = linkage_var.get()
    corr_thr = corr_thr_var.get()

    print("Ruta entrada:", ruta_in)
    print("Ruta salida:", ruta_out)
    print("Algoritmo:", algoritmo)
    print("Reducción:", reduccion, "Nivel:", nivel)
    print("Métrica:", metrica, "Normalización:", normalizacion)
    if algoritmo in ["kmeans", "kmedoids", "jerarquico"]:
        print("Clusters (k):", k)
    if algoritmo == "jerarquico":
        print("Linkage:", linkage_method)
    if algoritmo == "batchelor-wilkins":
        print("Correlación BWK:", corr_thr)

    print("\nCargando señales de entrada...")
    senales_dict = cargar_senales(ruta_in)
    print("Se han cargado", len(senales_dict), "señales")

    senal_elegida = seleccionar_senal(senales_dict)
    senales_dict = {senal_elegida: senales_dict[senal_elegida]}
    print("Señal seleccionada:", senal_elegida)

    print("\nEscalando señales...")
    senales_dict = escalar_senales(senales_dict, tipo=escalado_var.get())

    if normalizacion_var.get():
        print("Normalizando señales...")
        senales_dict = normalizar_senales(senales_dict)

    print("Reduciendo señales...")
    senales_reducidas_dict = reducir_senales(
        senales_dict,
        tecnica=reduccion_var.get(),
        nivel=nivel_var.get()
    )

    X, labels = construir_X(senales_reducidas_dict)
    print(f"\nMatriz X lista: {X.shape}, instancias: {len(labels)}")

    config = {
        "senal": senal_elegida,
        "algoritmo": algoritmo,
        "reduccion": reduccion,
        "nivel": nivel,
        "metrica": metrica,
        "normalizacion": normalizacion,
        "escalado": escalado,
        "clusters_k": k,
        "linkage": linkage_method,
        "corr_thr": corr_thr
    }

    if algoritmo == "kmeans":
        config["linkage"] = None
        config["corr_thr"] = None
        clasificar(
            X, labels,
            algoritmo="kmeans",
            ruta_entrada=ruta_in,
            ruta_salida=ruta_out,
            config=config,
            k=k
        )
    elif algoritmo == "kmedoids":
        config["linkage"] = None
        config["corr_thr"] = None
        clasificar(
            X, labels,
            algoritmo="kmedoids",
            ruta_entrada=ruta_in,
            ruta_salida=ruta_out,
            config=config,
            k=k
        )
    elif algoritmo == "jerarquico":
        config["corr_thr"] = None
        clasificar(
            X, labels,
            algoritmo="hierarchical",
            ruta_entrada=ruta_in,
            ruta_salida=ruta_out,
            config=config,
            k=k,
            linkage_method=linkage_method
        )
    elif algoritmo == "batchelor-wilkins":
        config["linkage"] = None
        config["clusters_k"] = None
        clasificar(
            X, labels,
            algoritmo="bwk",
            ruta_entrada=ruta_in,
            ruta_salida=ruta_out,
            config=config,
            corr_thr=corr_thr
        )
    
    messagebox.showinfo(
        "Clustering finalizado",
        f"Las señales han sido clasificadas.\nResultados guardados en:\n{ruta_out}"
    )


root = tk.Tk()
root.title("Herramienta de clustering TJ-II")
root.geometry("500x670")

ruta_var = tk.StringVar()
ruta_salida_var = tk.StringVar()
algoritmo_var = tk.StringVar(value="kmeans")
reduccion_var = tk.StringVar(value="DFT")
nivel_var = tk.IntVar(value=12)
metrica_var = tk.StringVar(value="euclidean")
normalizacion_var = tk.BooleanVar(value=False)
escalado_var = tk.StringVar(value="robust")
k_var = tk.IntVar(value=3)
linkage_var = tk.StringVar(value="ward")
corr_thr_var = tk.DoubleVar(value=0.7)

algoritmo_var.trace("w", actualizar_algoritmo)

tk.Button(root, text="Seleccionar ruta", command=seleccionar_ruta).pack()
tk.Label(root, textvariable=ruta_var).pack()
tk.Button(root, text="Seleccionar ruta de salida", command=seleccionar_ruta_salida).pack()
tk.Label(root, textvariable=ruta_salida_var).pack()

tk.Label(root, text="Algoritmo").pack()
for alg in ["kmeans", "kmedoids", "jerarquico", "batchelor-wilkins"]:
    tk.Radiobutton(root, text=alg, variable=algoritmo_var, value=alg).pack(anchor="w")

tk.Label(root, text="Reducción").pack()
for red in ["DFT", "Haar DWT", "Daubechies DWT"]:
    tk.Radiobutton(root, text=red, variable=reduccion_var, value=red).pack(anchor="w")

tk.Label(root, text="Nivel / Coeficientes").pack()
tk.Entry(root, textvariable=nivel_var).pack()

tk.Label(root, text="Métrica").pack()
metrica_radiobuttons = []
rb_eucl = tk.Radiobutton(root, text="Euclídea", variable=metrica_var, value="euclidean", command=actualizar_metrica)
rb_corr = tk.Radiobutton(root, text="Correlación", variable=metrica_var, value="correlation", command=actualizar_metrica)
rb_eucl.pack(anchor="w")
rb_corr.pack(anchor="w")
metrica_radiobuttons.extend([rb_eucl, rb_corr])

check_normalizacion = tk.Checkbutton(root, text="Normalización", variable=normalizacion_var)
check_normalizacion.pack(anchor="w")

tk.Label(root, text="Escalado").pack()
for esc in ["minmax", "robust", "standard"]:
    tk.Radiobutton(root, text=esc, variable=escalado_var, value=esc).pack(anchor="w")

# --- Frames dinámicos ---
frame_k = tk.Frame(root)
tk.Label(frame_k, text="Número de clusters (k):").pack(side="left")
tk.Entry(frame_k, textvariable=k_var, width=5).pack(side="left")

frame_linkage = tk.Frame(root)
tk.Label(frame_linkage, text="Método de enlace:").pack()
for l in ["single", "complete", "average", "ward"]:
    tk.Radiobutton(frame_linkage, text=l, variable=linkage_var, value=l).pack(anchor="w")

frame_corr = tk.Frame(root)
tk.Label(frame_corr, text="Umbral de correlación BWK:").pack(side="left")
tk.Entry(frame_corr, textvariable=corr_thr_var, width=5).pack(side="left")

tk.Button(root, text="Ejecutar", command=ejecutar).pack(pady=10)

actualizar_algoritmo()
root.mainloop()
