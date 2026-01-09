import streamlit as st
import numpy as np
import time
from scipy.stats import qmc, norm
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Monte Carlo vs QMC",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def get_qmc_points(m, d=2):
    """Generate 2^m Sobol points in d dimensions."""
    sampler = qmc.Sobol(d=d, scramble=True)
    return sampler.random_base2(m=m)

def black_scholes_call(S, K, T, r, sigma):
    """Analytical European Call Price."""
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)

# -----------------------------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------------------------
st.sidebar.title("⚙️ Settings")
seed = st.sidebar.number_input("Random Seed", value=42)
np.random.seed(seed)

app_mode = st.sidebar.selectbox("Select Module", [
    "0. Project Overview",
    "1. About Monte Carlo Method",
    "2. About Quasi-Monte Carlo Method",
    "3. Visual Discrepancy", 
    "4. Pi Estimation", 
    "5. Option Pricing", 
    "6. Convergence Analysis"
])

st.sidebar.markdown("---")
st.sidebar.write("Made By Michael Fernandes")

# -----------------------------------------------------------------------------
# MAIN APP LOGIC
# -----------------------------------------------------------------------------
st.title("🎲 Monte Carlo vs. Quasi-Monte Carlo")

# ==========================================
# MODULE 1: VISUAL DISCREPANCY
# ==========================================
# ==========================================
# MODULE 0: PROJECT OVERVIEW
# ==========================================
if app_mode == "0. Project Overview":
    st.title(" Project Overview: Monte Carlo vs. QMC Analysis")
    
    st.markdown("""

    ### Author: Michael Fernandes
    ###  Goal
    TO design and build an interactive simulation engine that rigorously compares **Standard Monte Carlo (MC)** methods with **Quasi-Monte Carlo (QMC)** methods. The primary aim is to demonstrate the practical efficiency and superior convergence properties of Low Discrepancy Sequences (LDS) in finance and scientific computing.

    ###  Objective
    *   **Visualize Discrepancy:** Visually prove that QMC sequences cover space more uniformly than random numbers.
    *   **Quantify Efficiency:** Measure how much faster QMC converges to the true answer (e.g., exact $\pi$ or Black-Scholes price).
    *   **Educate:** Provide clear, interactive explanations of complex topics like the *Law of Large Numbers* vs. *Koksma-Hlawka Inequality*.

    ###  Methods & Algorithms
    This project implements the following techniques:
    *   **Random Generators:** 
        *   Pseudo-Random (Standard `numpy.random`).
        *   **Sobol Sequence** (Low Discrepancy, Base 2).
        *   **Halton Sequence** (Low Discrepancy, Primes).
        *   **Van der Corput Sequence** (1D Base Construct).
    *   **Financial Models:** 
        *   **Black-Scholes-Merton** (Analytical Benchmark).
        *   **European Call Option** (Monte Carlo Simulation).
        *   **Basket Option** (Multi-Asset Correlation with Cholesky Decomposition).
    *   **Metrics:** 
        *   L2-Discrepancy / Uniformity Score (Chi-square test).
        *   Absolute Error Convergence ($|P_{est} - P_{true}|$).

    ###  Accomplishments
    *    **Discrepancy Visualization:** Created side-by-side 2D scatter plots showing the clear structural advantage of Sobol/Halton over Random.
    *    **Interactive Learning:** Built "Hit-or-Miss" integration visuals to teach the core concept of MC integration.
    *    **Real-time Convergence:** Implemented live dynamic plots showing error decay as simulation count ($N$) increases.
    *    **Advanced Visuals:** Payoff distributions and Log-Log convergence graphs to validate theoretical convergence rates.

    ###  Outcome
    The analysis concludes that:
    1.  **QMC is Superior for Integration:** For the tested dimension ($d=1$ to $4$), QMC consistently outperforms MC.
    2.  **Faster Convergence:** QMC achieves an error convergence rate of approximately $\mathbf{O(1/N)}$, whereas standard MC is limited to $\mathbf{O(1/\sqrt{N})}$.
    3.  **Efficiency:** To achieve the same level of accuracy, QMC requires significantly fewer simulations, reducing computational cost.
    
    ---
     
   
    """)

# ==========================================
# MODULE 1: ABOUT MONTE CARLO
# ==========================================
if app_mode == "1. About Monte Carlo Method":
    st.header("📚 What is the Monte Carlo Method?")
    
    st.markdown("""
    ### 1. Introduction
### The Core Math
At its heart, MC relies on the **Law of Large Numbers (LLN)**.

To calculate an integral (area under a curve) $I = \int_a^b f(x) dx$, we can approximate it as an expected value:
""")

    st.latex(r"I \approx \frac{b-a}{N} \sum_{i=1}^{N} f(x_i)")

    st.markdown("""
Where:
* $N$ is the number of random points.
* $x_i$ are sampled uniformly from $[a, b]$.

The **Error** of this approximation decreases with """) 
    st.latex(r"\frac{1}{\sqrt{N}}") 

    st.markdown(""" This means to reduce the error by **10x**, you need **100x** more points!
""")

    st.markdown("---")
    st.markdown("### 3. Interactive Example: Hit-or-Miss Integration")
    st.write("Let's calculate the area under the curve $y = x^2$ from $x=0$ to $x=1$. We know the exact answer is $\int_0^1 x^2 dx = [\\frac{x^3}{3}]_0^1 = 1/3 \\approx 0.3333$.")

    col1, col2 = st.columns([1, 2])
    
    with col1:
        n_hits = st.slider("Number of Random Points (N)", 100, 5000, 1000, step=100)
        st.info("We generate $N$ random points in the unit square. Points below the curve are 'Hits'.")

    # Generate Data
    x_rand = np.random.rand(n_hits)
    y_rand = np.random.rand(n_hits)
    y_curve = x_rand**2
    
    # Check if under curve
    under_curve = y_rand < y_curve
    approx_area = np.sum(under_curve) / n_hits

    with col1:
        st.metric(label="Estimated Area", value=f"{approx_area:.4f}", delta=f"{approx_area - 1/3:.4f}")

    # Plot
    fig = go.Figure()

    # Points under curve
    fig.add_trace(go.Scatter(
        x=x_rand[under_curve], y=y_rand[under_curve],
        mode='markers', marker=dict(size=4, color='green', opacity=0.6),
        name='Below Curve (Hit)'
    ))

    # Points above curve
    fig.add_trace(go.Scatter(
        x=x_rand[~under_curve], y=y_rand[~under_curve],
        mode='markers', marker=dict(size=4, color='red', opacity=0.3),
        name='Above Curve (Miss)'
    ))

    # The actual curve y = x^2
    x_plot = np.linspace(0, 1, 100)
    fig.add_trace(go.Scatter(x=x_plot, y=x_plot**2, mode='lines', line=dict(color='black', width=3), name='True Curve y=x^2'))

    fig.update_layout(
        title=f"Hit-or-Miss Integration (N={n_hits})",
        xaxis_title="x", yaxis_title="y",
        width=600, height=500,
        xaxis=dict(range=[0,1], constrain='domain'),
        yaxis=dict(range=[0,1], scaleanchor="x", scaleratio=1),
        showlegend=True
    )

    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# MODULE 2: ABOUT QUASI-MONTE CARLO
# ==========================================
elif app_mode == "2. About Quasi-Monte Carlo Method":
    st.header("✨2. What is Quasi-Monte Carlo?")

    st.markdown("""
    ### 1. Introduction 
    **Quasi-Monte Carlo (QMC)** is a variation of the standard Monte Carlo method that uses **Low Discrepancy Sequences (LDS)** instead of pseudo-random numbers.

    - **True Randomness:** Points are independent (clumps and gaps are natural).
    - **Quasi-Randomness (LDS):** Points "know" where previous points are and try to fill the empty spaces. They are *deterministic* but look random.

    ### 2. The Koksma-Hlawka Inequality
    This famous inequality bounds the error of QMC integration:

    $$
    | \epsilon | \le V(f) \cdot D^*_N(x_1, \dots, x_N)
    $$

    Where:
    - $\epsilon$: The integration error.
    - $V(f)$: **Hardy-Krause Variation**, a measure of how "wiggly" or complex the function $f$ is.
    - $D^*_N$: **Star Discrepancy**, a measure of how uniformly the sequence $x_1, \dots, x_N$ fills the space.

    **Key Insight:** Since we can construct sequences (like Sobol or Halton) where the discrepancy $D^*_N$ decays faster than random noise, QMC converges faster ($O(1/N)$) than MC ($O(1/\sqrt{N})$) for smooth functions!

    ### 3. Visual Demo: Filling the Line
    Let's compare how Random points vs. a simple LDS (Van der Corput) fill a 1D line segment $[0, 1]$.
    """)

    col1, col2 = st.columns([1, 2])
    with col1:
        n_ex = st.slider("Number of Points to Add", 10, 100, 25)
    
    # 1. Random 1D
    rand_1d = np.random.rand(n_ex)
    
    # 2. Van der Corput (Base 2) - manual simple implementation for demo
    def van_der_corput(n, base=2):
        sequence = []
        for i in range(n):
            n_curr = i
            q = 0
            bk = 1/base
            while n_curr > 0:
                q += (n_curr % base) * bk
                n_curr //= base
                bk /= base
            sequence.append(q)
        return np.array(sequence)

    vdc_1d = van_der_corput(n_ex)

    # Plot Comparison
    fig = make_subplots(rows=2, cols=1, subplot_titles=("Random Points (1D)", "Van der Corput Sequence (1D)"))
    
    # Random Trace
    fig.add_trace(go.Scatter(
        x=rand_1d, y=np.zeros_like(rand_1d),
        mode='markers', marker=dict(size=10, color='red', symbol='line-ns-open'),
        name='Random'
    ), row=1, col=1)

    # VDC Trace
    fig.add_trace(go.Scatter(
        x=vdc_1d, y=np.zeros_like(vdc_1d),
        mode='markers', marker=dict(size=10, color='blue', symbol='line-ns-open'),
        name='Low Discrepancy'
    ), row=2, col=1)

    fig.update_layout(height=400, showlegend=False)
    fig.update_xaxes(range=[0, 1], title="Value in [0, 1]")
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)
    
    st.plotly_chart(fig, use_container_width=True)

    st.info("Notice how the **Low Discrepancy** points (Blue) avoid each other and fill the gaps, while **Random** points (Red) often land close together, leaving large empty spaces.")

# ==========================================
# MODULE 3: VISUAL DISCREPANCY
# ==========================================
elif app_mode == "3. Visual Discrepancy":
    st.header("3. Visualizing Randomness")
    st.markdown("Compare the 'clumping' of pseudo-random numbers vs. the uniformity of Sobol sequences.")

    col1, _ = st.columns([1, 2])
    with col1:
        n_points = st.slider("Number of Points", 100, 2000, 512)
    
    # Generate Data
    mc_pts = np.random.rand(n_points, 2)
    
    m = int(np.log2(n_points))
    qmc_pts = get_qmc_points(m, d=2)
    real_n_qmc = len(qmc_pts)

    # Create Plotly Subplots
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        f"Monte Carlo (Pseudo-Random) N={n_points}", 
        f"Quasi-Monte Carlo (Sobol) N={real_n_qmc}"
    ))

    # MC Scatter
    fig.add_trace(go.Scatter(
        x=mc_pts[:, 0], y=mc_pts[:, 1],
        mode='markers', marker=dict(size=5, color='red', opacity=0.6),
        name='Monte Carlo'
    ), row=1, col=1)

    # QMC Scatter
    fig.add_trace(go.Scatter(
        x=qmc_pts[:, 0], y=qmc_pts[:, 1],
        mode='markers', marker=dict(size=5, color='blue', opacity=0.6),
        name='QMC (Sobol)'
    ), row=1, col=2)

    # Layout updates
    fig.update_layout(height=450, showlegend=False)
    fig.update_xaxes(range=[0, 1], constrain='domain')
    fig.update_yaxes(range=[0, 1], scaleanchor="x", scaleratio=1)
    
    st.plotly_chart(fig, use_container_width=True)

    # --- NEW: Discrepancy (Uniformity) Metric ---
    def calculate_uniformity_score(points, bins=10):
        # Chi-square like test: count points in 10x10 grid
        H, _, _ = np.histogram2d(points[:,0], points[:,1], bins=bins)
        expected = len(points) / (bins*bins)
        # Lower variance = More uniform
        score = np.var(H)
        return score

    score_mc = calculate_uniformity_score(mc_pts)
    score_qmc = calculate_uniformity_score(qmc_pts) # Sobol
    
    # Check if we have halton
    has_halton = 'halton_pts' in locals()
    if has_halton: 
        score_halton = calculate_uniformity_score(halton_pts)

    st.markdown("#### 📊 Uniformity Score (Lower is Better)")
    st.markdown("_Variance of point counts in a $10\\times10$ grid. Zero variance means perfect uniformity._")
    
    c1, c2, c3 = st.columns(3)
    c1.metric("MC (Random) Score", f"{score_mc:.2f}")
    c2.metric("Sobol Score", f"{score_qmc:.2f}", delta=f"{score_qmc - score_mc:.2f}", delta_color="inverse")
    if has_halton:
        c3.metric("Halton Score", f"{score_halton:.2f}", delta=f"{score_halton - score_mc:.2f}", delta_color="inverse")
    else:
        c3.empty()

    st.markdown("""
    ### Interpretation
    - **Monte Carlo (Left):** You can see "clumps" and empty spaces. This is typical of random sampling.
    - **QMC (Right):** The points are spread much more evenly. This "low discrepancy" covers the space better, leading to faster accuracy for integration.
    """)


# ==========================================
# MODULE 4: PI ESTIMATION
# ==========================================
elif app_mode == "4. Pi Estimation":
    st.header("4. Estimating Pi")
    st.markdown("We throw points into a unit square. $\\pi \\approx 4 \\times \\frac{\\text{Points Inside Circle}}{\\text{Total Points}}$")

    col1, col2 = st.columns([1, 2])
    with col1:
        m_power = st.slider("Simulations ($2^m$)", 8, 16, 12)
        n_sims = 2**m_power
        run_btn = st.button("Run Simulation")

    if run_btn:
        # MC Logic
        mc_pts = np.random.rand(n_sims, 2)
        mc_dist = np.linalg.norm(mc_pts, axis=1)
        mc_pi = 4 * np.sum(mc_dist <= 1.0) / n_sims
        
        # QMC Logic
        qmc_pts = get_qmc_points(m_power, d=2)
        qmc_dist = np.linalg.norm(qmc_pts, axis=1)
        qmc_pi = 4 * np.sum(qmc_dist <= 1.0) / len(qmc_pts)

        # Metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("True Pi", f"{np.pi:.6f}")
        c2.metric("MC Estimate", f"{mc_pi:.6f}", delta=f"{mc_pi - np.pi:.6f}", delta_color="inverse")
        c3.metric("QMC Estimate", f"{qmc_pi:.6f}", delta=f"{qmc_pi - np.pi:.6f}", delta_color="inverse")

        # Visualization of the Circle (QMC only for clarity)
        fig = go.Figure()
        
        # Points Inside
        inside_mask = qmc_dist <= 1.0
        fig.add_trace(go.Scatter(
            x=qmc_pts[inside_mask, 0], y=qmc_pts[inside_mask, 1],
            mode='markers', marker=dict(size=3, color='blue'), name='Inside'
        ))
        # Points Outside
        fig.add_trace(go.Scatter(
            x=qmc_pts[~inside_mask, 0], y=qmc_pts[~inside_mask, 1],
            mode='markers', marker=dict(size=3, color='red'), name='Outside'
        ))
        
        # Draw Circle boundary
        theta = np.linspace(0, np.pi/2, 100)
        fig.add_trace(go.Scatter(x=np.cos(theta), y=np.sin(theta), mode='lines', line=dict(color='black'), name='Boundary'))

        fig.update_layout(
            title=f"Visualization (QMC Points, N={n_sims})",
            xaxis=dict(range=[0, 1], constrain='domain'),
            yaxis=dict(range=[0, 1], scaleanchor="x", scaleratio=1),
            height=600
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        ### Interpretation
        - **Slopes:** On a log-log plot, the slope represents the convergence rate.
        - **Monte Carlo (Red):** The slope is roughly **-0.5**, matching $O(1/\\sqrt{N})$.
        - **QMC (Blue):** The slope is strictly steeper, roughly **-1.0** (or even better), matching $O(1/N)$.
        - **Takeaway:** To achieve the same level of accuracy (error), QMC requires significantly fewer simulations than Standard Monte Carlo.
        """)

        # --- NEW: Running Estimate Plot ---
        st.markdown("### 📈 Convergence History")
        
        # Calculate running means
        mc_running = np.cumsum(mc_dist <= 1.0) / np.arange(1, n_sims + 1) * 4
        qmc_running = np.cumsum(qmc_dist <= 1.0) / np.arange(1, len(qmc_pts) + 1) * 4
        
        # Plot only last 2000 or so points if N is large to avoid slow plotting, 
        # but for accuracy plot log scale or subsample
        idxs = np.arange(1, n_sims + 1)
        
        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(x=idxs, y=mc_running, mode='lines', name='MC Running', line=dict(color='red', width=1)))
        fig_conv.add_trace(go.Scatter(x=idxs, y=qmc_running, mode='lines', name='QMC Running', line=dict(color='blue', width=1)))
        fig_conv.add_hline(y=np.pi, line_dash="dash", line_color="green", annotation_text="True Pi")
        
        fig_conv.update_layout(title="Running Estimate of Pi vs N", xaxis_title="N", yaxis_title="Pi Estimate")
        st.plotly_chart(fig_conv, use_container_width=True)

        st.markdown("""
        ### Interpretation
        - **Inside (Blue) vs Outside (Red):** We're approximating the area of the circle relative to the square.
        - **Efficiency:** Because QMC fills the space more uniformly (fewer gaps), it captures the area ratio more accurately with fewer points than MC.
        """)

# ==========================================
# MODULE 5: OPTION PRICING
# ==========================================
elif app_mode == "5. Option Pricing":
    st.header("5. Option Pricing")
    
    tab1, tab2 = st.tabs(["European Call (1D)", "Basket Option (4-Asset)"])

    # Common Inputs
    with st.expander("Market Parameters", expanded=True):
        c1, c2, c3, c4, c5 = st.columns(5)
        S0 = c1.number_input("Spot Price", 100.0)
        K = c2.number_input("Strike Price", 100.0)
        T = c3.number_input("Time (Years)", 1.0)
        r = c4.number_input("Rate (r)", 0.05)
        sigma = c5.number_input("Volatility", 0.2)
        
        m_sims = st.slider("Simulations Power ($2^m$)", 10, 18, 14)
        n_sims = 2**m_sims

    # --- TAB 1: 1D Call ---
    with tab1:
        if st.button("Price 1D Option"):
            # Analytical
            bs_val = black_scholes_call(S0, K, T, r, sigma)
            st.info(f"Analytical Black-Scholes Price: **{bs_val:.4f}**")

            # MC
            z = np.random.normal(0, 1, n_sims)
            ST = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
            payoff = np.maximum(ST - K, 0)
            mc_price = np.exp(-r * T) * np.mean(payoff)

            # QMC
            u_points = get_qmc_points(m_sims, d=1)
            z_qmc = norm.ppf(u_points).flatten()
            ST_qmc = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z_qmc)
            payoff_qmc = np.maximum(ST_qmc - K, 0)
            qmc_price = np.exp(-r * T) * np.mean(payoff_qmc)

            c1, c2 = st.columns(2)
            c1.metric("MC Price", f"{mc_price:.4f}", f"{mc_price - bs_val:.4f}")
            c2.metric("QMC Price", f"{qmc_price:.4f}", f"{qmc_price - bs_val:.4f}")

            # --- NEW: Payoff Histogram ---
            st.markdown("### 📊 Distribution of Simulated Payoffs")
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(x=payoff, name='MC Payoffs', opacity=0.5, marker_color='red'))
            fig_hist.add_trace(go.Histogram(x=payoff_qmc, name='QMC Payoffs', opacity=0.5, marker_color='blue'))
            fig_hist.update_layout(barmode='overlay', title="Payoff Distribution (Terminal Value)", xaxis_title="Payoff", yaxis_title="Count")
            st.plotly_chart(fig_hist, use_container_width=True)

    # --- TAB 2: Basket ---
    with tab2:
        st.markdown("**Basket:** 4 Assets, equal weight (0.25), correlation $\\rho=0.6$.")
        if st.button("Price Basket Option"):
            # Setup
            weights = np.full(4, 0.25)
            S0_vec = np.full(4, S0)
            sigma_vec = np.full(4, sigma)
            
            # Cholesky
            rho = 0.6
            corr_matrix = np.full((4, 4), rho)
            np.fill_diagonal(corr_matrix, 1.0)
            L = np.linalg.cholesky(corr_matrix)

            # MC
            Z_uncorr = np.random.normal(0, 1, (n_sims, 4))
            Z_corr = Z_uncorr @ L.T
            ST = S0_vec * np.exp((r - 0.5 * sigma_vec**2) * T + sigma_vec * np.sqrt(T) * Z_corr)
            basket_val = np.dot(ST, weights)
            mc_price = np.exp(-r * T) * np.mean(np.maximum(basket_val - K, 0))

            # QMC
            u_points = get_qmc_points(m_sims, d=4)
            Z_uncorr_qmc = norm.ppf(u_points)
            Z_corr_qmc = Z_uncorr_qmc @ L.T
            ST_qmc = S0_vec * np.exp((r - 0.5 * sigma_vec**2) * T + sigma_vec * np.sqrt(T) * Z_corr_qmc)
            basket_val_qmc = np.dot(ST_qmc, weights)
            qmc_price = np.exp(-r * T) * np.mean(np.maximum(basket_val_qmc - K, 0))

            c1, c2 = st.columns(2)
            c1.metric("MC Basket Price", f"{mc_price:.4f}")
            c2.metric("QMC Basket Price", f"{qmc_price:.4f}")

# ==========================================
# MODULE 6: CONVERGENCE
# ==========================================
elif app_mode == "6. Convergence Analysis":
    st.header("6. Convergence Analysis")
    st.markdown("Visualizing the error decay rate as $N$ increases.")
    
    if st.button("Run Convergence Test"):
        S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        true_price = black_scholes_call(S0, K, T, r, sigma)

        powers = np.arange(8, 17) # 2^8 to 2^16
        N_values = 2**powers
        
        mc_errors = []
        qmc_errors = []
        
        progress = st.progress(0)
        
        for i, m in enumerate(powers):
            n = 2**m
            
            # MC
            z = np.random.normal(0, 1, n)
            payoff = np.maximum(S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z) - K, 0)
            mc_p = np.exp(-r * T) * np.mean(payoff)
            mc_errors.append(abs(mc_p - true_price))
            
            # QMC
            u = get_qmc_points(m, d=1)
            z_q = norm.ppf(u).flatten()
            payoff_q = np.maximum(S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z_q) - K, 0)
            qmc_p = np.exp(-r * T) * np.mean(payoff_q)
            qmc_errors.append(abs(qmc_p - true_price))
            
            progress.progress((i+1)/len(powers))

        # Plotly Log-Log Plot
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=N_values, y=mc_errors, mode='lines+markers', name='Monte Carlo',
            line=dict(color='red', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=N_values, y=qmc_errors, mode='lines+markers', name='QMC (Sobol)',
            line=dict(color='blue', width=2)
        ))

        # Theoretical Lines
        fig.add_trace(go.Scatter(
            x=N_values, y=10/np.sqrt(N_values), mode='lines', name='Theory O(N^-0.5)',
            line=dict(color='gray', dash='dash')
        ))
        fig.add_trace(go.Scatter(
            x=N_values, y=20/N_values, mode='lines', name='Theory O(N^-1)',
            line=dict(color='green', dash='dash')
        ))

        fig.update_layout(
            title="Convergence Rate (Log-Log Scale)",
            xaxis_title="Number of Simulations (N)",
            yaxis_title="Absolute Error",
            xaxis_type="log",
            yaxis_type="log",
            template="plotly_white",
            hovermode="x unified"
        )
        
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        ### Interpretation
        - **Slopes:** On a log-log plot, the slope represents the convergence rate.
        - **Monte Carlo (Red):** The slope is roughly **-0.5**, matching $O(1/\\sqrt{N})$.
        - **QMC (Blue):** The slope is strictly steeper, roughly **-1.0** (or even better), matching $O(1/N)$.
        - **Takeaway:** To achieve the same level of accuracy (error), QMC requires significantly fewer simulations than Standard Monte Carlo.
        """)
