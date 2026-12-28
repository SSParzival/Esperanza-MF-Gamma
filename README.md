# Efecto de pesos Pareto normalizados sobre la tasa esperada de monofacts en esquemas de ocupación finita

**Autores:** Matías Valenzuela Lucero y Víctor Verdugo  
**Afiliación:** Instituto de Ingeniería Matemática y Computacional, Pontificia Universidad Católica de Chile  
**Evento:** XXII Escuela de Verano en Matemáticas Discretas (UAI, Campus Viña del Mar, enero de 2027)

## Artículo y póster

El artículo completo con motivación, demostraciones analíticas (reducción de Rao–Blackwell, propiedades de $\mu_{\mathrm{unif}}$, límites exactos en $\gamma \to 0^+$, $\ell \to \infty$ y $\gamma \to \infty$, y corolario de sobre-muestreo extremo), tablas extendidas y discusión, junto con el póster final en formato A1, están disponibles en:

- **[paper_monofacts_pareto.pdf](paper_monofacts_pareto.pdf)** (artículo completo)
- **[poster_monofacts_pareto_A1.pdf](poster_monofacts_pareto_A1.pdf)** (póster A1)

## Resumen

Este estudio caracteriza la aplicación $\gamma \mapsto \mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$ cuando se asignan pesos independientes $W_i \sim \mathrm{Pareto}(1,\gamma)$ a $\ell$ hechos verdaderos y se normalizan en el símplex ($P_i = R_i := W_i / \sum_{j=1}^{\ell} W_j$). Mediante esperanza condicional e intercambiabilidad, el problema se reduce a $m\,\mathbb{E}_\gamma[R_1(1-R_1)^{m-1}]$, con reducción estricta de varianza para $m \ge 2$. Al explorar el plano $(m,\ell)$ emerge una transición de primer orden en la razón $c = m/\ell$ (asintóticamente $c_{\mathrm{crit}} \approx 1.623$): bajo el umbral domina el régimen uniforme ($\gamma^* \to \infty$); sobre él aparece un óptimo interior finito que preserva una fracción $\Theta(1)$ del soporte como monofacts (decaimiento polinomial $O(\ell/m)$ en la escala de Good–Turing frente al colapso exponencial uniforme).

## Estructura del repositorio

- `paper_monofacts_pareto.pdf`: artículo completo sincronizado con el póster A1.
- `poster_monofacts_pareto_A1.pdf`: póster final en tamaño A1 (XXII Escuela de Verano en Matemáticas Discretas 2027).
- `config_simulacion.json`: parámetros únicos de configuración de las simulaciones.
- `src/`:
  - `modelo_mf.py`: evaluación numéricamente estable en escala logarítmica desplazada, acumulación incremental por bloques y detección suave de inflexiones.
  - `ejecutar_simulaciones.py`: ejecución reproducible de los bloques experimentales.
  - `exportar_latex.py`: exportación automática de figuras vectoriales PDF, tablas `booktabs` y macros LaTeX.
  - `generar_figuras_teoria.py`: figuras vectoriales de los límites asintóticos exactos ($\Psi(\gamma,c)$ y salto en $\gamma^*(c)$).
- `resultados_MF/`: tablas CSV generadas e índice de artefactos.
- `figuras_MF/`: figuras exploratorias PNG del cuaderno original.
- `simulacion_E_MF_gamma.ipynb`: cuaderno exploratorio original.

## Reproducción rápida

```bash
python3 src/ejecutar_simulaciones.py --config config_simulacion.json
python3 src/generar_figuras_teoria.py
```
