# What can we infer from traffic counts?

## Two demand matrices, one set of flows

Run `python examples/junction.py`. Origins A and B send traffic through one junction to C and D. Two additional direct roads to C cost more and initially carry no flow. The observed link vector in input order is $(50,50,50,50,0,0)$. Given the margins alone, the feasible submatrix has the form

$$
D(t)=\begin{pmatrix}t&50-t\\50-t&t\end{pmatrix},\qquad 0\le t\le 50.
$$

Every one of these matrices loads the four junction roads identically. The example uses `ODBounds` to compute the interval from the network and the observations. It uses the generating matrix only to simulate observations and check the answer.

```python
from odivia.experimental import ODBounds

problem = ODBounds([(network, flows)], productions, attractions)
bounds = problem.range(0, 3)  # A to C
print(bounds.minimum, bounds.maximum)
```

For each observed network, the experimental solver builds its shortest-path graph at the measured flows. Its linear programs constrain origin flows to sum to the observations, enforce conservation, and share a single OD matrix across networks. `linear_range(weights)` returns extrema of a weighted sum. The two demand witnesses attain the endpoints for that objective. Bounds for different cells need not be jointly attainable.

Now close the junction exit to C. A → C traffic must take the direct road, whose flow is exactly $t$. Forecasts for this road span 0 to 50. If we also observe 40 trips on this road after closure and assume unchanged demand, the joint interval collapses to 40.

This calculation assumes full noiseless counts on every link, fixed margins, no intrazonal trips and the same zone IDs and units across observations. The active graph and LP feasibility checks use numerical tolerances. The resulting intervals describe compatibility with these assumptions. They carry no probability coverage. Use `recover` for fitting partial counts.

## When does a local forecast become inaccurate?

Run `python examples/sensors/forecast.py`. The [scenario](../examples/sensors/scenario.py) has two traveller populations and a congestible road from the junction to C. Increase the A → C transit time, keeping all other exogenous parameters fixed. `JointResponse.forward` gives the derivative of traffic on the road with respect to the extra transit time. Multiply that derivative by the proposed change, solve the new joint equilibrium and compare.

| Added minutes | Predicted increase in trips | Recomputed increase | Absolute difference |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.2235 | 0.2206 | 0.0029 |
| 0.5 | 1.1175 | 1.0465 | 0.0710 |
| 1.0 | 2.2350 | 1.9546 | 0.2803 |
| 2.0 | 4.4699 | 3.3861 | 1.0838 |

The linear approximation becomes less accurate here as the change grows. An accurate derivative at one point does not establish accuracy for a large policy change. The [sensor study](joint-response.md) asks which second observation helps distinguish a transit delay from a change in road capacity.
