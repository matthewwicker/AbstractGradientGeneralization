\section{Setup}

Let $\D$ be a distribution over examples $z \in \Z$. Let $S=(z_1,\dots,z_m)\sim \D^m$ be the training sample.
A (possibly randomized) learning algorithm $A$ maps a dataset to parameters $w_S := A(S)$.

Let $\ell(w,z)\in[0,1]$ be a bounded loss. Define the population and empirical risks
\[
R(w) := \E_{z\sim \D}[\ell(w,z)],
\qquad
R_S(w) := \frac{1}{m}\sum_{i=1}^m \ell(w,z_i).
\]
For a replacement value $u\in \Z$ and index $i\in[m]$, define the replaced dataset
\[
S^{(i\leftarrow u)} := (z_1,\dots,z_{i-1},u,z_{i+1},\dots,z_m),
\qquad
w_{S^{(i\leftarrow u)}} := A(S^{(i\leftarrow u)}).
\]
Throughout, we consider \emph{worst-case} replacement values $u \in \Z$ (not necessarily drawn from $\D$).

\section{Stability bounds on expected generalization gap}

Define the per-test-point, index-averaged one-point replacement stability
\begin{equation}
g_S(z)
:=
\frac{1}{m}\sum_{i=1}^m
\sup_{u\in\Z}\Big(\ell(w_S,z)-\ell(w_{S^{(i\leftarrow u)}},z)\Big).
\label{eq:gSz}
\end{equation}

\paragraph{Fact (stability $\Rightarrow$ expected generalization).}
Under standard measurability assumptions,
\begin{equation}
\E\!\left[R(w_S)-R_S(w_S)\mid S\right]
\;\le\;
\E_{z\sim \D}\big[g_S(z)\big].
\label{eq:stab2gen}
\end{equation}
This is the standard ``plug stability into generalization (in expectation)'' step
used in stability-based analyses (e.g., Kuzborskij--Lampert).

Thus, it suffices to upper-bound $g_S(z)$ and then estimate the expectation over $z\sim\D$.

\section{Baseline: worst-case-over-index one-point certificate}

Define the per-test-point worst-case one-point stability
\begin{equation}
\epsilon_1(S;z)
:=
\max_{i\in[m]}\ \sup_{u\in\Z}\Big(\ell(w_S,z)-\ell(w_{S^{(i\leftarrow u)}},z)\Big).
\label{eq:eps1}
\end{equation}
Since an average is at most a maximum,
\begin{equation}
g_S(z)\le \epsilon_1(S;z).
\label{eq:g_le_eps1}
\end{equation}

\paragraph{Validation-set estimate.}
Let $V=\{z'_1,\dots,z'_n\}\sim \D^n$ be an independent validation set.
Define
\[
\widehat{\mu}_1(S) := \frac{1}{n}\sum_{j=1}^n \epsilon_1(S;z'_j).
\]
Since $\epsilon_1(S;z)\in[0,1]$, Hoeffding's inequality gives, for any $\delta\in(0,1)$,
\begin{equation}
\Pr\!\left(
\E_{z\sim\D}[\epsilon_1(S;z)]
\le
\widehat{\mu}_1(S) + \sqrt{\frac{\log(1/\delta)}{2n}}
\ \bigg|\ S
\right)\ge 1-\delta.
\label{eq:hoeff_eps1}
\end{equation}
Combining \eqref{eq:stab2gen}, \eqref{eq:g_le_eps1}, and \eqref{eq:hoeff_eps1} yields the certificate
\begin{equation}
\Pr\!\left(
\E[R(w_S)-R_S(w_S)\mid S]
\le
\widehat{\mu}_1(S) + \sqrt{\frac{\log(1/\delta)}{2n}}
\ \bigg|\ S
\right)\ge 1-\delta.
\label{eq:cert_baseline}
\end{equation}

\section{Rank-aware tightening: bounding the $k$-th worst one-point effect}

Define per-index one-point effects at test point $z$:
\begin{equation}
a_i(S;z)
:=
\sup_{u\in\Z}\Big(\ell(w_S,z)-\ell(w_{S^{(i\leftarrow u)}},z)\Big),
\qquad i\in[m].
\label{eq:ai}
\end{equation}
Let $a_{(1)}(S;z)\ge a_{(2)}(S;z)\ge \cdots \ge a_{(m)}(S;z)$ be the sorted values.

\paragraph{Definition (rank-aware certificate).}
Assume we can compute or certify quantities $\epsilon_k(S;z)$ such that
\begin{equation}
\epsilon_k(S;z) \ge a_{(k)}(S;z),
\qquad k=1,\dots,m.
\label{eq:rank_cert_def}
\end{equation}

\paragraph{Proposition (rank-averaged stability bound).}
Under \eqref{eq:rank_cert_def},
\begin{equation}
g_S(z)
=
\frac{1}{m}\sum_{i=1}^m a_i(S;z)
=
\frac{1}{m}\sum_{k=1}^m a_{(k)}(S;z)
\le
\frac{1}{m}\sum_{k=1}^m \epsilon_k(S;z)
=: \epsilon_{\mathrm{avg}}(S;z).
\label{eq:g_le_epsavg}
\end{equation}
Moreover, $\epsilon_{\mathrm{avg}}(S;z)\le \epsilon_1(S;z)$ whenever $\epsilon_k(S;z)\le \epsilon_1(S;z)$ for all $k$.

\paragraph{Validation-set certificate.}
Define
\[
\widehat{\mu}_{\mathrm{avg}}(S) := \frac{1}{n}\sum_{j=1}^n \epsilon_{\mathrm{avg}}(S;z'_j)
= \frac{1}{n}\sum_{j=1}^n \frac{1}{m}\sum_{k=1}^m \epsilon_k(S;z'_j).
\]
Since $\epsilon_{\mathrm{avg}}(S;z)\in[0,1]$, Hoeffding gives
\begin{equation}
\Pr\!\left(
\E_{z\sim\D}[\epsilon_{\mathrm{avg}}(S;z)]
\le
\widehat{\mu}_{\mathrm{avg}}(S) + \sqrt{\frac{\log(1/\delta)}{2n}}
\ \bigg|\ S
\right)\ge 1-\delta,
\label{eq:hoeff_epsavg}
\end{equation}
and combining with \eqref{eq:stab2gen} and \eqref{eq:g_le_epsavg} yields
\begin{equation}
\Pr\!\left(
\E[R(w_S)-R_S(w_S)\mid S]
\le
\widehat{\mu}_{\mathrm{avg}}(S) + \sqrt{\frac{\log(1/\delta)}{2n}}
\ \bigg|\ S
\right)\ge 1-\delta.
\label{eq:cert_rankaware}
\end{equation}

\paragraph{Sparse ranks.}
If $\epsilon_k(S;z)$ is computed only for $k\in\{k_1<\cdots<k_R\}$, one may enforce monotonicity
$\epsilon_{k_1}\ge \cdots \ge \epsilon_{k_R}$ (by post-processing) and upper-bound the missing ranks piecewise:
\[
\sum_{k=1}^m \epsilon_k(S;z)
\le
\sum_{r=1}^{R-1}(k_{r+1}-k_r)\,\epsilon_{k_r}(S;z)
+
(m-k_R+1)\,\epsilon_{k_R}(S;z).
\]
Substitute this bound into \eqref{eq:g_le_epsavg} and proceed as above.
