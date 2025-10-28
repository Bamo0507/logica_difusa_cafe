"""
--- Variables de entrada para determinar tipo de café:

hora del dia -> 0-23
Nivel de suenio -> 0 nada de suenio y 10 mucho suenio
Preferencia de azucar -> 0 nada dulce y 10 muy dulce

--- Salida:

Se trabajara con un indice de 0-100 las categorías serían:

0-20 -> Descafeinado
20-40 -> Latte
40-55 -> Capuchino
55-75 -> Americano
75-100 -> Espresso
"""

"""
Conjuntos Difusos:

Hora: madrugada (0-6), mañana (6-12), tarde (12-17), noche (18-23)
Nivel de suenio: bajo, medio, alto (0-10)
Azucar: baja, media, alta (0-10)
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt

# Universo
# Entradas
# arange - inicio, fin, incremento (paso)
hora = ctrl.Antecedent(np.arange(0, 24.1, 0.1), 'hora')
suenio = ctrl.Antecedent(np.arange(0, 10.1, 0.1), 'suenio')
azucar = ctrl.Antecedent(np.arange(0, 10.1, 0.1), 'azucar')

# Salida
recomendacion = ctrl.Consequent(np.arange(0, 100.1, 0.1), 'recomendacion')

# --------------------------------------------------------------------

# Funciones de membresia - Determinan como mapeamos las categorias
# Triangular (trimf(universe, [a, b, c]))
# Es un triangulo con pico en b.
# a -> inicio del ascenso, b -> pico, c -> fin del descenso

# Trapezoidal (trapmf(universe, [a, b, c, d]))
# Comportamiento similar al triangulo, pero se tienen dos puntos donde la pertenencia es 1.
# a -> arranca en 0, b -> empieza a ser 1, c -> sigue siendo 1, d -> vuelve a 0

# Hora
# por ejemplo, aqui se dice que de 0 a 3 es fijo madrugada, y de 3 a 6 se pierde esa pertenencia
hora['madrugada'] = fuzz.trapmf(hora.universe, [0, 0, 3, 6])
hora['manana'] = fuzz.trimf(hora.universe, [5, 9, 12])
hora['tarde'] = fuzz.trimf(hora.universe, [11.5, 15, 18])
hora['noche'] = fuzz.trapmf(hora.universe, [17, 20, 24, 24])

# Suenio
suenio['bajo'] = fuzz.trapmf(suenio.universe, [0, 0, 2.5, 4])
suenio['medio'] = fuzz.trimf(suenio.universe, [3, 5, 7])
suenio['alto'] = fuzz.trapmf(suenio.universe, [6, 7.5, 10, 10])

# Azucar
azucar['baja'] = fuzz.trapmf(azucar.universe, [0, 0, 2.5, 4])
azucar['media'] = fuzz.trimf(azucar.universe, [3, 5, 7])
azucar['alta'] = fuzz.trapmf(azucar.universe, [6, 7.5, 10, 10])

# Recomendacion
# gaussmf se encarga de crear una campana de gauss, alrededor de los valores dados
# el primer valor es el centro de la campana, el segundo es la desviacion estandar
recomendacion['descafeinado'] = fuzz.gaussmf(recomendacion.universe, 10, 6)
recomendacion['latte'] = fuzz.gaussmf(recomendacion.universe, 30, 7)
recomendacion['capuchino'] = fuzz.gaussmf(recomendacion.universe, 48, 6)
recomendacion['americano'] = fuzz.gaussmf(recomendacion.universe, 65, 7)
recomendacion['espresso'] = fuzz.gaussmf(recomendacion.universe, 85, 6)

hora.view()
plt.savefig("hora.png", dpi=300)
plt.close()

suenio.view()
plt.savefig("suenio.png", dpi=300)
plt.close()

azucar.view()
plt.savefig("azucar.png", dpi=300)
plt.close()

recomendacion.view()
plt.savefig("recomendacion.png", dpi=300)
plt.close()

# --------------------------------------------------------------
# Reglas
reglas = []

reglas += [
    ctrl.Rule((hora['madrugada'] | hora['manana']) & suenio['alto'], recomendacion['espresso']),
    ctrl.Rule(hora['manana'] & suenio['medio'] & azucar['media'], recomendacion['capuchino']),
    ctrl.Rule(hora['tarde'] & suenio['medio'], recomendacion['americano']),
    ctrl.Rule(hora['noche'] & suenio['bajo'], recomendacion['descafeinado']),
    ctrl.Rule((hora['tarde'] | hora['noche']) & azucar['alta'], recomendacion['latte']),
    ctrl.Rule(azucar['baja'] & suenio['alto'], recomendacion['americano']),
    ctrl.Rule(hora['madrugada'] & azucar['baja'], recomendacion['espresso']),
    # Reglas para casos intermedios
    ctrl.Rule(suenio['medio'] & azucar['alta'], recomendacion['capuchino']),
    ctrl.Rule(suenio['bajo'] & azucar['media'], recomendacion['latte']),
    ctrl.Rule(suenio['alto'] & azucar['media'], recomendacion['americano']),
]

system = ctrl.ControlSystem(reglas)
simulator = ctrl.ControlSystemSimulation(system)

# ------------------------------------------------------------
# Helpers
def etiqueta_cafe(index: float) -> str:
    if index < 20:
        return "Descafeinado"
    if index < 40:
        return "Latte"
    if index < 55:
        return "Capuchino"
    if index < 75:
        return "Americano"
    return "Espresso"

def recomendar(hora, suenio, azucar):
    simulator.input['hora'] = float(hora)
    simulator.input['suenio'] = float(suenio)
    simulator.input['azucar'] = float(azucar)
    simulator.compute()
    index = float(simulator.output['recomendacion'])
    return index, etiqueta_cafe(index)

# --------------------------------------------------------------
# Ejemplos con casos quemados
escenarios = [
    (7,  8, 2,  "Mañana, mucho sueño, poca azúcar → fuerte"),
    (21, 2, 1,  "Noche, poco sueño, poca azúcar → baja cafeína"),
    (15, 5, 7,  "Tarde, sueño medio, azúcar alta → algo cremoso/dulce"),
    (10, 6, 5,  "Media mañana, sueño medio-alto, azúcar media"),
    (1,  7, 0,  "Madrugada, mucho sueño, cero azúcar"),
    (18, 4, 9,  "Inicio de noche, poco sueño, muy dulce"),
]

for hora, suenio, azucar, nota in escenarios:
    index, label = recomendar(hora, suenio, azucar)
    print(f"Entrada(hora={hora}, suenio={suenio}, azucar={azucar}) => indice={index:.1f} -> {label} | {nota}")