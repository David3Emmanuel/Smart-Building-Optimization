package BuildingMaintenanceOptimization {
    doc /* Four-layer framework for sequencing building maintenance and renewal
           interventions over a multi-year horizon: cost, failure risk and carbon
           under budget, labour, material and access constraints, robust to
           uncertain climate trajectories.

           Layer names follow Figure 3-1; interfaces follow Section 3.2. The
           transition rule, the nine constraints and the minimax criterion are
           stated in the doc strings of the parts that own them, not formalised
           as expressions. */

    // ---- 1. Objects passed between layers (Section 3.2) ----
    item def ParameterSet {
        doc /* Everything the projection and the selection need beyond the condition
               model: cost, labour, material and access windows per component and
               action, the consequence weight of the space each component serves,
               the state failure probabilities, the per-period caps and the
               emission factors. Vectors run component-major then action; money is
               in 2026 naira and a period is a quarter.

               restoredState carries -1 for an action that does not restore
               condition (do-nothing and routine maintenance), otherwise the state
               the action restores, 1 for the new state. comfortCritical marks the
               components the comfort constraint covers, so the kernel can apply the
               floor to them alone. */
        attribute components : Integer;
        attribute actions : Integer;
        attribute states : Integer;
        attribute periods : Integer;
        attribute materialTypes : Integer;
        attribute costNaira : Real[0..*];
        attribute labourHours : Real[0..*];
        attribute materialQuantity : Real[0..*];
        attribute windowPeriods : Integer[0..*];
        attribute consequenceWeight : Real[0..*];
        attribute zone : Integer[0..*];
        attribute componentClass : String[0..*];
        attribute restoredState : Integer[0..*];
        attribute failureProbability : Real[0..*];
        attribute comfortCritical : Boolean[0..*];
        attribute embodiedKgCO2e : Real[0..*];
        attribute operationalKgCO2e : Real[0..*];
        attribute discountFactor : Real = 0.985;
        attribute budgetNaira : Real[0..*];
        attribute labourCap : Real[0..*];
        attribute materialCap : Real[0..*];
        attribute zoneCap : Integer = 2;
        attribute conditionFloor : Real = 0.60;
        attribute failureCap : Real = 0.10;
    }

    item def InitialStateDistribution {
        doc /* The probability of each condition state in the first period, one
               vector per component, each summing to one. */
        attribute components : Integer;
        attribute probability : Real[0..*];
    }

    item def TransitionMatrices {
        doc /* One row-stochastic matrix per component, action and scenario, states
               on both axes from 1 new to K failed. The baseline carries the
               do-nothing and routine-maintenance rows; the scaled version applies
               the scenario factor off-diagonal and restores the row sum on the
               diagonal. An improving action is a row of zeros but for the
               restored state. */
        attribute states : Integer;
        attribute baseline : Real[0..*];
        attribute scaled : Real[0..*];
    }

    item def ScenarioFactors {
        doc /* The climate acceleration factor per component class and scenario,
               1.0 for the reference and above 1 for the projections. */
        attribute scenarios : Integer;
        attribute names : String[0..*];
        attribute factor : Real[0..*];
    }

    item def ComfortScores {
        doc /* The comfort value of each condition state for the systems the
               comfort constraint covers, and the floor they are held above. */
        attribute value : Real[0..*];
        attribute floorValue : Real = 0.90;
    }

    item def PlanSet {
        doc /* Plans from the epsilon-constraint grid, with the robust plan and the
               minimum-distance plan flagged. A plan is one action index per
               component per period. */
        attribute plan : Integer[0..*];
        attribute costNaira : Real[0..*];
        attribute failureRisk : Real[0..*];
        attribute carbonKgCO2e : Real[0..*];
        attribute isRobust : Boolean[0..*];
        attribute isMinimumDistance : Boolean[0..*];
    }

    item def FrameworkOutputs {
        doc /* Component ranking by expected failure probability under the robust
               plan, the reference-scenario front, the intervention schedule and the
               cross-scenario regret table. */
        attribute ranking : Real[0..*];
        attribute frontCostNaira : Real[0..*];
        attribute frontRisk : Real[0..*];
        attribute frontCarbonKgCO2e : Real[0..*];
        attribute schedule : Integer[0..*];
        attribute regret : Real[0..*];
    }

    item def TestConditions {
        doc /* What a check applies: the climate factor values to sweep, and the
               constraints or objectives to remove one at a time. */
        attribute factorValues : Real[0..*];
        attribute ablatedConstraints : String[0..*];
        attribute ablatedObjectives : String[0..*];
    }

    item def VerificationReport {
        doc /* One row per check: the case, the measurement it made, the value it
               was read against, and whether the difference was null. */
        attribute caseName : String[0..*];
        attribute measured : Real[0..*];
        attribute comparator : Real[0..*];
        attribute verdict : Boolean[0..*];
    }

    // ---- 2. Interfaces ----
    port def ParamsPort {
        doc /* Carries the parameter set. */
        item parameters : ParameterSet;
    }

    port def StatePort {
        doc /* Carries the initial state distribution. */
        item initialState : InitialStateDistribution;
    }

    port def MatricesPort {
        doc /* Carries the transition matrices. */
        item matrices : TransitionMatrices;
    }

    port def FactorsPort {
        doc /* Carries the scenario factors. */
        item factors : ScenarioFactors;
    }

    port def ComfortPort {
        doc /* Carries the comfort scores. */
        item comfort : ComfortScores;
    }

    port def PlansPort {
        doc /* Carries the plan set. */
        item plans : PlanSet;
    }

    port def TestsPort {
        doc /* Carries the test conditions. */
        item tests : TestConditions;
    }

    port def ResultsPort {
        doc /* Carries the framework outputs. */
        item results : FrameworkOutputs;
    }

    port def ReportPort {
        doc /* Carries the verification report. */
        item report : VerificationReport;
    }

    // ---- 3. Behaviour ----
    action def AssembleInventory {
        doc /* Reads the asset register, the condition survey and the cost, labour
               and material data into the parameter set and the initial state
               distribution. */
        out params : ParameterSet;
        out state : InitialStateDistribution;
    }

    action def BuildProjection {
        doc /* Builds each baseline matrix from a published service life and
               discretizes it over the K states at equal intervals of the
               cumulative distribution, applies the scenario factor off-diagonal
               with the stay probability restored on the diagonal, and evaluates
               the expected failure probability and the comfort score from
               phi(k) and kappa(i,k). */
        in params : ParameterSet;
        out matrices : TransitionMatrices;
        out factors : ScenarioFactors;
        out comfort : ComfortScores;
    }

    action def AdvanceCondition {
        doc /* One period of the Markov step:
               pi'(i,k') = sum over a and k of P(i,k,k';a) * w(i,a,k), with w the
               action-state product, forced to pi(i,k) where that action is chosen
               and zero elsewhere. */
        in distribution : Real[0..*];
        in matrices : TransitionMatrices;
        in chosenAction : Integer[0..*];
        out nextDistribution : Real[0..*];
    }

    action def SelectInterventions {
        doc /* Solves the mixed-integer programme with its nine constraints, sweeps
               the epsilon grid on cost and failure risk, minimizes the maximum
               normalized regret over the projection scenarios, and keeps the
               robust plan and the minimum-distance plan. */
        in params : ParameterSet;
        in matrices : TransitionMatrices;
        in factors : ScenarioFactors;
        in comfort : ComfortScores;
        out plans : PlanSet;
    }

    action def ReportResults {
        doc /* Ranks components by expected failure probability under the robust
               plan, draws the reference-scenario front with the robust plan beside
               it, and writes the schedule and the regret table. */
        in plans : PlanSet;
        out results : FrameworkOutputs;
    }

    // ---- 4. Layers ----
    part def InventoryLayer {
        doc /* Layer 1, inventory and parameters. Assembles the components, the
               spaces they serve, the condition states, and the cost, labour,
               material and access-window parameters (Sections 3.3, 3.6).
               Condition and energy observations enter here and only here, as the
               initial state and as recalibration evidence; nothing reads live
               telemetry (Section 3.5). */
        port outParams : ParamsPort;
        port outState : StatePort;
        action assemble : AssembleInventory;
    }

    part def ProjectionLayer {
        doc /* Layer 2, condition projection. Builds each baseline matrix from a
               published service life and discretizes it over the K condition
               states, applies the climate factor, and carries phi(k) and
               kappa(i,k) into the expected failure probability and the comfort
               score (Sections 3.3.2-3.3.5).

               Under do-nothing and routine maintenance every off-diagonal cell
               scales by theta and the stay probability is reduced so the row
               remains a distribution; the factor stops at the first of its two
               bounds. Major repair and replacement are not scaled: the row is
               degenerate on the restored state tau(a). */
        attribute states : Integer = 4;
        attribute periodYears : Real = 0.25;
        port inParams : ParamsPort;
        port inState : StatePort;
        port inTest : TestsPort;
        port outMatrices : MatricesPort;
        port outFactors : FactorsPort;
        port outComfort : ComfortPort;
        action build : BuildProjection;
    }

    part def SelectionLayer {
        doc /* Layer 3, intervention selection. Mixed-integer linear programme over
               quarterly periods: one action per component per period, minimizing
               discounted cost, space-weighted failure risk and carbon, subject to
               nine constraints - one action, budget, labour, material,
               operational windows, zone capacity, failure-probability cap,
               condition floor and comfort floor (Section 3.4.3).

               Resilience is minimax normalised regret across the projection
               scenarios, carried by a scalar z, not a fourth objective
               (Section 3.4.4). The front is generated by the epsilon-constraint
               method on the cost and risk axes (Section 3.4.5); the robust plan
               and the minimum-distance plan are both reported (Section 3.4.6).

               Figure 3-1 labels the handoff from the projection "state
               distributions". The programme consumes the matrices themselves,
               because the state distribution is a decision variable propagated in
               Section 3.4.1, not an input. */
        attribute horizonYears : Real = 30.0;
        attribute objectives : Integer = 3;
        attribute constraints : Integer = 9;
        port inMatrices : MatricesPort;
        port inFactors : FactorsPort;
        port inComfort : ComfortPort;
        port inTest : TestsPort;
        port outPlans : PlansPort;
        action propagate : AdvanceCondition;
        action solve : SelectInterventions;
    }

    part def DecisionSupportLayer {
        doc /* Layer 4, decision support. Ranks components by expected failure
               probability under the robust plan, draws the reference-scenario
               front with the robust plan beside it, and issues the schedule,
               regret table and single-page dashboard (Section 3.8). */
        port inPlans : PlansPort;
        port outResults : ResultsPort;
        action report : ReportResults;
    }

    part def VerificationLayer {
        doc /* Verification and validation (Section 3.7). Internal only, since no
               outcome is measured: enumeration of small instances checked against
               the MILP, three baselines (B1 threshold repair, B2 constraint
               ablation, B3 objective ablation), a rank-correlation diagnostic on
               risk and carbon, and a sensitivity sweep over ten parameters.

               The dashed arrows in Figure 3-1 run from here into the projection and
               the selection, because the checks drive those layers rather than
               consume their output: the climate factor is moved across its range,
               and the constraints and objectives are ablated. */
        port outToProjection : TestsPort;
        port outToSelection : TestsPort;
        port outReport : ReportPort;
    }

    // ---- 5. The framework ----
    part def MaintenanceFramework {
        doc /* The four layers in sequence. Data pass in one direction and nothing
               closes back to the inventory, so recalibrating transition
               parameters from observed outcomes is outside the model
               (Section 3.2). */
        part inventory : InventoryLayer;
        part projection : ProjectionLayer;
        part selection : SelectionLayer;
        part support : DecisionSupportLayer;
        part checks : VerificationLayer;

        connect inventory.outParams to projection.inParams;
        connect inventory.outState to projection.inState;

        connect projection.outMatrices to selection.inMatrices;
        connect projection.outFactors to selection.inFactors;
        connect projection.outComfort to selection.inComfort;

        connect selection.outPlans to support.inPlans;

        connect checks.outToProjection to projection.inTest;
        connect checks.outToSelection to selection.inTest;

        // Requirement trace (Table 3-1)
        satisfy R1_ClimateResponse by projection;
        satisfy R2_MultiPeriodConstraints by selection;
        satisfy R3_Robustness by selection;
        satisfy R4_Comparison by checks;
    }

    // ---- 6. Requirements (Table 3-1) ----
    requirement R1_ClimateResponse {
        doc /* R1 Deterioration responds to projected climate.
               Design element: Markov transition with a scenario factor per
               component class.
               Test: the factor moved across its range.
               Comparator: the plan at a factor of one. */
    }

    requirement R2_MultiPeriodConstraints {
        doc /* R2 Multi-period planning under labour, material and access.
               Design element: nine-constraint programme over quarterly periods.
               Test: the labour, material, window and zone constraints removed.
               Comparator: B2. */
    }

    requirement R3_Robustness {
        doc /* R3 Uncertainty treated by robustness.
               Design element: minimax normalised regret across the projection
               scenarios.
               Test: the robust plan compared with the plan optimized for the
               reference scenario.
               Comparator: reference-optimized plan. */
    }

    requirement R4_Comparison {
        doc /* R4 Comparison against simpler policies.
               Design element: three baselines, simulated or ablated.
               Test: the comparison itself.
               Comparator: B1, B2, B3. */
    }

    // ---- 7. Verification cases (Section 3.7, Table 3-1) ----
    verification def ClimateFactorSweep {
        doc /* Moves the climate factor across its range and records the plan it
               produces. Pass when the schedule changes with the factor; the plan
               at a factor of one is the comparator. */
        objective requirementToVerify {
            verify requirement r1 : R1_ClimateResponse;
        }
    }

    verification def ConstraintAblation {
        doc /* Removes the labour, material, window and zone constraints and
               compares the result with B2. Pass when the plan changes and the B2
               plan shows a high breach rate against a narrow cost gap. */
        objective requirementToVerify {
            verify requirement r2 : R2_MultiPeriodConstraints;
        }
    }

    verification def RobustPlanComparison {
        doc /* Compares the robust plan with the plan optimized for the reference
               scenario, reading the regret table. Pass when the two schedules
               differ, which is what the scenario factors buy. */
        objective requirementToVerify {
            verify requirement r3 : R3_Robustness;
        }
    }

    verification def BaselineComparison {
        doc /* Compares the framework plan with B1, B2 and B3 on cost, failure risk
               and carbon, and runs the risk-carbon rank correlation before
               claiming three objectives. Pass when neither ablation returns a
               null difference. */
        objective requirementToVerify {
            verify requirement r4 : R4_Comparison;
        }
    }

    verification climateFactorSweep : ClimateFactorSweep {
        subject projection : ProjectionLayer;
        objective verificationRun {
            verify R1_ClimateResponse :>> r1;
        }
        action sweep {
            out plans : PlanSet[0..*];
        }
        action compare {
            in plans : PlanSet[0..*];
            out verdict : Boolean;
        }
        return verdict : Boolean = compare.verdict;
    }

    verification constraintAblation : ConstraintAblation {
        subject selection : SelectionLayer;
        objective verificationRun {
            verify R2_MultiPeriodConstraints :>> r2;
        }
        action ablate {
            out planAtAblation : PlanSet[0..*];
        }
        action compare {
            in planAtAblation : PlanSet[0..*];
            out verdict : Boolean;
        }
        return verdict : Boolean = compare.verdict;
    }

    verification robustPlanComparison : RobustPlanComparison {
        subject selection : SelectionLayer;
        objective verificationRun {
            verify R3_Robustness :>> r3;
        }
        action comparePlans {
            out regret : Real[0..*];
        }
        action read {
            in regret : Real[0..*];
            out verdict : Boolean;
        }
        return verdict : Boolean = read.verdict;
    }

    verification baselineComparison : BaselineComparison {
        subject framework : MaintenanceFramework;
        objective verificationRun {
            verify R4_Comparison :>> r4;
        }
        action compareBaselines {
            out difference : Real[0..*];
        }
        action read {
            in difference : Real[0..*];
            out verdict : Boolean;
        }
        return verdict : Boolean = read.verdict;
    }
}
