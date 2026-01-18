import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Locale;

public final class Lab3Variant5 {

    private static final String PHASE_PORTRAIT_FILE = "trajectories_original.csv";
    private static final String COMPARE_EQ1_FILE = "compare_eq1.csv";
    private static final String COMPARE_EQ2_FILE = "compare_eq2.csv";

    private static final String PHASE_HEADER = "trajId,t,x,y\n";
    private static final String COMPARE_HEADER = "trajId,system,t,x,y\n";

    private static final double MAX_ABS_COORD = 50.0;
    private static final double MAX_ABS_DERIV = 1e6; 
    private static final int MAX_BAD_STEPS = 2;
    private Lab3Variant5() {}

    public static void main(String[] args) throws IOException {
        Locale.setDefault(Locale.US);

        Config cfg = Config.defaultConfig();

        VectorField original = VectorField.originalVariant5();

        writePhasePortrait(cfg, original);
        writeComparisonNearEquilibria(cfg, original);

        System.out.println("Done. Files: " + PHASE_PORTRAIT_FILE + ", " + COMPARE_EQ1_FILE + ", " + COMPARE_EQ2_FILE);
    }

    private record Config(
            double portraitT0,
            double portraitT1,
            int portraitSteps,
            int gridSize,
            double xMin,
            double xMax,
            double yMin,
            double yMax,

            double compareT0,
            double compareT1,
            int compareSteps,
            double eps,
            double compareRadius
    ) {
        static Config defaultConfig() {
            return new Config(
                    0.0,
                    4.0,
                    4000,
                    9,
                    -2.0, 2.0,
                    -3.0, 1.0,

                    0.0,
                    2.0, 
                    4000,
                    0.02,
                    0.25
            );
        }

        double portraitH() {
            return (portraitT1 - portraitT0) / portraitSteps;
        }

        double compareH() {
            return (compareT1 - compareT0) / compareSteps;
        }
    }

    private static void writePhasePortrait(Config cfg, VectorField original) throws IOException {
        try (BufferedWriter out = new BufferedWriter(new FileWriter(PHASE_PORTRAIT_FILE))) {
            out.write(PHASE_HEADER);

            int trajId = 0;
            for (int i = 0; i < cfg.gridSize; i++) {
                double x0 = lerp(cfg.xMin, cfg.xMax, i, cfg.gridSize);
                for (int j = 0; j < cfg.gridSize; j++) {
                    double y0 = lerp(cfg.yMin, cfg.yMax, j, cfg.gridSize);

                    integrateToCsvPhasePortrait(
                            out,
                            trajId,
                            cfg.portraitT0,
                            cfg.portraitH(),
                            cfg.portraitSteps,
                            x0,
                            y0,
                            original
                    );

                    trajId++;
                }
            }
        }
    }

    private static void writeComparisonNearEquilibria(Config cfg, VectorField original) throws IOException {
        Equilibrium eq1 = new Equilibrium(1.0, 0.0, Jacobian.atEq1());
        Equilibrium eq2 = new Equilibrium(-1.0, -2.0, Jacobian.atEq2());

        writeComparisonForOneEq(cfg, original, eq1, COMPARE_EQ1_FILE);
        writeComparisonForOneEq(cfg, original, eq2, COMPARE_EQ2_FILE);
    }

    private static void writeComparisonForOneEq(Config cfg, VectorField original, Equilibrium eq, String fileName)
            throws IOException {

        double[][] d = {
                { cfg.eps, 0.0 },
                { -cfg.eps, 0.0 },
                { 0.0, cfg.eps },
                { 0.0, -cfg.eps },
                { cfg.eps, cfg.eps }
        };

        VectorField linear = VectorField.linear(eq.A);

        try (BufferedWriter out = new BufferedWriter(new FileWriter(fileName))) {
            out.write(COMPARE_HEADER);

            for (int k = 0; k < d.length; k++) {
                double x0 = eq.xe + d[k][0];
                double y0 = eq.ye + d[k][1];

                integrateToCsvCompare(out, k, "orig",
                        cfg.compareT0, cfg.compareH(), cfg.compareSteps,
                        x0, y0, original,
                        eq, cfg.compareRadius
                );

                integrateLinearToCsvCompare(out, k, "lin",
                        cfg.compareT0, cfg.compareH(), cfg.compareSteps,
                        x0, y0, eq, linear,
                        cfg.compareRadius
                );
            }
        }
    }

    private static void integrateToCsvPhasePortrait(
            BufferedWriter out,
            int trajId,
            double t0,
            double h,
            int steps,
            double x0,
            double y0,
            VectorField field
    ) throws IOException {
        double t = t0;
        double x = x0;
        double y = y0;

        if (!isStateOk(x, y)) {
            return;
        }
        out.write(trajId + "," + t + "," + x + "," + y + "\n");

        int badSteps = 0;
        for (int i = 0; i < steps; i++) {
            State next = rk4StepSafe(t, x, y, h, field);
            if (next == null) {
                break;
            }

            t = next.t;
            x = next.x;
            y = next.y;

            if (!isStateOk(x, y)) {
                badSteps++;
                if (badSteps >= MAX_BAD_STEPS) break;
                continue;
            }
            badSteps = 0;

            out.write(trajId + "," + t + "," + x + "," + y + "\n");
        }
    }

    private static void integrateToCsvCompare(
            BufferedWriter out,
            int trajId,
            String tag,
            double t0,
            double h,
            int steps,
            double x0,
            double y0,
            VectorField field,
            Equilibrium eq,
            double radius
    ) throws IOException {
        double t = t0;
        double x = x0;
        double y = y0;

        if (!isStateOk(x, y) || !isNearEq(x, y, eq, radius)) {
            return;
        }
        out.write(trajId + "," + tag + "," + t + "," + x + "," + y + "\n");

        int badSteps = 0;
        for (int i = 0; i < steps; i++) {
            State next = rk4StepSafe(t, x, y, h, field);
            if (next == null) break;

            t = next.t;
            x = next.x;
            y = next.y;

            if (!isStateOk(x, y)) {
                badSteps++;
                if (badSteps >= MAX_BAD_STEPS) break;
                continue;
            }
            badSteps = 0;

            if (!isNearEq(x, y, eq, radius)) {
                break;
            }

            out.write(trajId + "," + tag + "," + t + "," + x + "," + y + "\n");
        }
    }

    private static void integrateLinearToCsvCompare(
            BufferedWriter out,
            int trajId,
            String tag,
            double t0,
            double h,
            int steps,
            double x0,
            double y0,
            Equilibrium eq,
            VectorField linearField,
            double radius
    ) throws IOException {
        double t = t0;

        double u1 = x0 - eq.xe;
        double u2 = y0 - eq.ye;

        double x = eq.xe + u1;
        double y = eq.ye + u2;

        if (!isStateOk(x, y) || !isNearEq(x, y, eq, radius)) {
            return;
        }

        out.write(trajId + "," + tag + "," + t + "," + x + "," + y + "\n");

        int badSteps = 0;
        for (int i = 0; i < steps; i++) {
            State next = rk4StepSafe(t, u1, u2, h, linearField);
            if (next == null) break;

            t = next.t;
            u1 = next.x;
            u2 = next.y;

            x = eq.xe + u1;
            y = eq.ye + u2;

            if (!isStateOk(x, y)) {
                badSteps++;
                if (badSteps >= MAX_BAD_STEPS) break;
                continue;
            }
            badSteps = 0;

            if (!isNearEq(x, y, eq, radius)) {
                break;
            }

            out.write(trajId + "," + tag + "," + t + "," + x + "," + y + "\n");
        }
    }

    private static State rk4StepSafe(double t, double x, double y, double h, VectorField field) {
        Derivative k1 = field.eval(x, y);
        if (!isDerivOk(k1)) return null;

        Derivative k2 = field.eval(
                x + (h / 2.0) * k1.dx,
                y + (h / 2.0) * k1.dy
        );
        if (!isDerivOk(k2)) return null;

        Derivative k3 = field.eval(
                x + (h / 2.0) * k2.dx,
                y + (h / 2.0) * k2.dy
        );
        if (!isDerivOk(k3)) return null;

        Derivative k4 = field.eval(
                x + h * k3.dx,
                y + h * k3.dy
        );
        if (!isDerivOk(k4)) return null;

        double xNext = x + (h / 6.0) * (k1.dx + 2.0 * k2.dx + 2.0 * k3.dx + k4.dx);
        double yNext = y + (h / 6.0) * (k1.dy + 2.0 * k2.dy + 2.0 * k3.dy + k4.dy);

        if (!Double.isFinite(xNext) || !Double.isFinite(yNext)) {
            return null;
        }

        return new State(t + h, xNext, yNext);
    }

    private interface VectorField {
        Derivative eval(double x, double y);

        static VectorField originalVariant5() {
            return (x, y) -> new Derivative(
                    Math.atan(y - x + 1.0),
                    Math.sinh(x - y - x * x)
            );
        }

        static VectorField linear(double[][] A) {
            return (u1, u2) -> new Derivative(
                    A[0][0] * u1 + A[0][1] * u2,
                    A[1][0] * u1 + A[1][1] * u2
            );
        }
    }

    private record Derivative(double dx, double dy) {}
    private record State(double t, double x, double y) {}
    private record Equilibrium(double xe, double ye, double[][] A) {}

    private static final class Jacobian {
        private Jacobian() {}

        static double[][] atEq1() {
            return new double[][]{
                    { -1.0,  1.0 },
                    { -1.0, -1.0 }
            };
        }

        static double[][] atEq2() {
            return new double[][]{
                    { -1.0,  1.0 },
                    {  3.0, -1.0 }
            };
        }
    }

    private static boolean isStateOk(double x, double y) {
        if (!Double.isFinite(x) || !Double.isFinite(y)) return false;
        return Math.abs(x) <= MAX_ABS_COORD && Math.abs(y) <= MAX_ABS_COORD;
    }

    private static boolean isDerivOk(Derivative d) {
        if (d == null) return false;
        if (!Double.isFinite(d.dx) || !Double.isFinite(d.dy)) return false;
        return Math.abs(d.dx) <= MAX_ABS_DERIV && Math.abs(d.dy) <= MAX_ABS_DERIV;
    }

    private static boolean isNearEq(double x, double y, Equilibrium eq, double radius) {
        double dx = x - eq.xe;
        double dy = y - eq.ye;
        return dx * dx + dy * dy <= radius * radius;
    }

    private static double lerp(double a, double b, int i, int n) {
        if (n <= 1) return a;
        double t = (double) i / (double) (n - 1);
        return a + (b - a) * t;
    }
}
