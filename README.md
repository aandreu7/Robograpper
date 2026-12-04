# Cosecha de tomates — IsaacSim 6.2

Control para Franka Panda y la API experimental de movimiento de IsaacSim 6.2.
La escena contiene diez frutos con uniones rompibles de 18 N. El agarre utiliza
contacto y fricción; no se crean uniones entre el robot y el fruto ni se escriben
poses de los frutos para transportarlos.

## Ejecución

Desde PowerShell:

```powershell
& 'C:\Users\andre\Desktop\IsaacSim\IsaacSim\python.bat' 'C:\Users\andre\Desktop\IsaacSim\IsaacSim_scripts\harvest_env.py'
```

Para abrir la variante agrícola con el brazo en reposo, añade `--field`:

```powershell
& 'C:\Users\andre\Desktop\IsaacSim\IsaacSim\python.bat' 'C:\Users\andre\Desktop\IsaacSim\IsaacSim_scripts\harvest_env.py' --field
```

El campo tiene ocho hileras con surcos, tutores y riego por goteo. La primera
empieza con la tomatera de cosecha, anclada al terreno y con diez frutos
interactivos. Un claro la separa de las tomateras vecinas, que aportan geometría
RGB-D sin colisiones. Para repetir las vistas del campo, ejecuta
`capture_tomato_field.py` con el mismo `python.bat` desde el proyecto.

El arranque standalone incluye `--vulkan`, recomendado por Isaac Sim para
evitar la pantalla negra del viewport que puede aparecer en Windows con RTX.

También se puede importar `harvest_env` desde una sesión de IsaacSim y ejecutar
`env = harvest_env.TomatoHarvestEnv()`, `await env.reset_async()` y
`env.harvest_all()`. La importación no inicia automáticamente la cosecha.
El modo standalone abre ventana; las pruebas automatizadas usan el servidor local.
La ventana standalone permanece abierta al terminar para inspeccionar la escena.

## Captura RGB-D de la hilera

```powershell
& 'C:\Users\andre\Desktop\IsaacSim\IsaacSim\python.bat' 'C:\Users\andre\Documents\ChatGPT\RoboGrapper\capture_tomato_dataset.py' --samples 15 --resume
```

Cada entrada del manifiesto corresponde a una escena y contiene dos vistas
sincronizadas. En cada vista, `rgb.png` y `geometry.npz` guardan la imagen,
profundidad métrica, validez e IDs de instancia. `labels.json` guarda la
calibración y los frutos visibles en coordenadas de esa cámara. `sample.json`
identifica los frutos de toda la planta, su color, tamaño y vistas con visibilidad.
El lote se guarda en `tomato_dataset_zoom15`. Cada captura centra la planta
desde la posición original de la cámara y ajusta la focal para dejar al menos
14 píxeles de margen respecto a su geometría proyectada. Los intrínsecos y la
pose de cada vista corresponden a ese encuadre.

## Validación reproducible

Iniciar IsaacSim con `--enable isaacsim.code_editor.python_server`, PhysX activo,
y ejecutar el cliente incluido en la instalación:

```powershell
python 'C:\Users\andre\Desktop\IsaacSim\IsaacSim\skills\isaac-sim-remote\scripts\isaacsim_send.py' --context validation --timeout 30 --execution-timeout 1200 --fire-and-forget --file 'C:\Users\andre\Documents\ChatGPT\RoboGrapper\validate_harvest.py'
```

Para un solo fruto, añadir `--arg "targets=['Tomato_01']"`.
El cliente devuelve un identificador de tarea; el ensayo continúa en IsaacSim.
`validation_report.json` contiene el resultado por fruto, la conservación de los
ya depositados y los desplazamientos de frutos todavía en la planta. El ensayo
falla si alguno se desplaza más de 3 cm o un fruto depositado deja de estar
estable dentro de la cesta. Ante una excepción conserva la escena para diagnóstico.

## Control y geometría

- Palma y planificador usan explícitamente el mismo frame `panda_hand`.
- Posiciones de frutos y dedos leídas del estado físico, no del USD inicial.
- Postura inicial válida, ganancias de brazo amortiguadas y cierre limitado a 20 N por dedo.
- Planificación global hasta seguridad; aproximación cartesiana a 12 cm,
  servo fino y extracción inversa hasta la posición de seguridad de 18 cm.
- La entrada registra los objetivos articulares y la extracción los recorre al
  revés para conservar la rama de cinemática inversa. Se mide la desviación real
  y se aborta si supera 12 mm. El umbral de captura es 4 mm.
- Tras soltar, la pinza vacía sale por la trayectoria inversa del transporte
  antes de planificar el regreso a home, que exige convergencia verificada.
- Mallas convexas ovoides sin escalas no uniformes y material físico de fricción
  asignado explícitamente. Los frutos no seleccionados permanecen como obstáculos.
- Cesta en `(-0.25, 0.40, 0)` para el robot frontal: la ubicación anterior
  `(0, 0.55, 0)` dejaba el depósito cerca del límite de alcance según la orientación.

Los límites de distancia y precisión están expuestos en `cumotion_harvest.py`.
La alcanzabilidad depende de la orientación y de la trayectoria, no de un corte
esférico fijo. La validación corresponde a la escena procedural con semilla 42,
un robot y PhysX; no establece compatibilidad con otras escenas o Newton.

## Resultado verificado

El 13 de noviembre de 2026, con IsaacSim `6.2.0-rc.14`, la versión instalada
completó los diez tomates desde una escena nueva sin intervención durante la
tanda. Resultado: **10/10 OK_CESTA**, en 330,984 segundos. Todos los frutos ya
depositados superaron las comprobaciones posteriores. El máximo desplazamiento
de un fruto pendiente fue 0,131 mm. Evidencia: `validation_report.json`.

Los tres scripts están instalados en `C:\Users\andre\Desktop\IsaacSim\IsaacSim_scripts`;
sus hashes coinciden con los probados en este proyecto. Los originales están
conservados en la subcarpeta `backup_codex_20261113`. Ejecutar `harvest_env.py`;
`harvest_tomatoes.py` se conserva como implementación antigua y no se utiliza.

## Entrenamiento RGB-D con dos vistas

`train_tomato_rgbd.py` procesa cada pareja derecha/izquierda conjuntamente. Las
15 queries se ordenan por coordenada horizontal proyectada del centro en la
cámara derecha (desempate por ID). Se incluyen frutos visibles en al menos una
vista; para un fruto oculto a la derecha se proyecta su centro real sobre dicha
cámara. Las salidas de posición están en el sistema de la cámara derecha. La
validación compara cada query con su mismo índice, sin reasignar predicciones.
Los frutos ocultos en ambas vistas quedan fuera del objetivo.

Utiliza un directorio de salida nuevo y vuelve a entrenar: los checkpoints del
modelo de una sola vista no son compatibles con esta arquitectura. Ejemplo:

```powershell
python train_tomato_rgbd.py --output training_runs/rgbd_paired --rgb-weights model_weights/resnet18-f37072fd.pth
```
