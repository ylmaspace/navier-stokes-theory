# Jorge L?pez Sus?n — Laboratorio Navier–Stokes

## Inicio automático

Al abrir `NavierStokes-Engine.exe`, el programa muestra una única pregunta:

**¿Cuántas investigaciones quieres ejecutar?**

- Introduce un número del **1 al 11** para ejecutar esa cantidad.
- Introduce **MAX** para generar investigaciones continuamente hasta detener el motor.

No es necesario escribir comandos para iniciar la investigación. El motor prepara cada configuración, ejecuta la auditoría preliminar, descarta los casos que no cumplen los criterios y envía los candidatos que pasan a una verificación más exigente.

## Controles durante la investigación

En Windows se utilizan teclas sencillas, sin escribir comandos:

| Tecla | Acción |
|---|---|
| P | Pausar al terminar el cálculo actual |
| R | Reanudar |
| D | Detener de forma segura y guardar el progreso |
| E | Mostrar el estado |
| I | Abrir la carpeta de informes |
| Q | Solicitar salida segura |

El motor conserva los resultados completados y puede recuperar una sesión interrumpida cuando coincide el presupuesto seleccionado.

## Informes destacados

Cada investigación conserva sus informes en una carpeta propia:

`reports/research/<id-de-sesión>/candidate_<número>/`

Si una investigación supera **todas** las comprobaciones preliminares y avanzadas, el motor abre automáticamente `verification_report.md` con el Bloc de notas de Windows. También conserva los archivos JSON para análisis reproducible.

En el ejecutable empaquetado, los datos se guardan en:

`%LOCALAPPDATA%\Navier-Stokes Lab\NavierStokesLab\reports`

En el proyecto ejecutado desde código fuente, se guardan en la carpeta `reports` del repositorio.

## Qué se comprueba

La auditoría preliminar incluye ocho comprobaciones numéricas para el caso de Taylor–Green periódico y sin forzamiento. Si todas se superan, se ejecuta la batería avanzada, que incluye:

1. Repetibilidad del método espectral desde instancias nuevas.
2. Refinamiento temporal con tres pasos distintos.
3. Finitud de los estados calculados en cada paso.
4. Incompresibilidad durante las trayectorias.
5. Monotonía de energía cinética en el modelo sin forzamiento.
6. Identidad de disipación viscosa.
7. Contraste de un modo de cizalladura con solución semidiscreta exacta usando el método independiente.
8. Trayectoria de Taylor–Green con diferencias finitas y Heun RK2.
9. Concordancia cuantitativa entre los campos finales de los dos métodos numéricos.

El filtro inicial y la batería avanzada son pruebas de software y experimentos numéricos. Sus resultados no establecen una cota rigurosa del error continuo ni prueban una afirmación del Instituto Clay.

## Alcance científico actual

El motor estudia una familia limitada de configuraciones numéricas para el caso periódico, sin forzamiento, con datos iniciales de Taylor–Green. La secuencia de candidatos puede ampliarse, pero no explora todas las condiciones iniciales admisibles, todas las geometrías ni todas las clases de forzamiento.

Los resultados satisfactorios se etiquetan como **candidatos reproducibles numéricamente**. No deben describirse como soluciones del problema del milenio, demostraciones de regularidad global ni pruebas de explosión.

Una demostración válida requiere un argumento matemático riguroso para una formulación oficial concreta, seguido de revisión experta y del proceso de publicación y aceptación correspondiente. El programa no puede certificar esos requisitos ni prometer elegibilidad para el premio.

## Compilación en Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\build_desktop.ps1
.\dist\NavierStokes-Engine.exe
```

El ejecutable es una aplicación de consola nativa de Windows; no utiliza una interfaz gráfica ni requiere PySide6.
