namespace Godot;

public static partial class Mathf
{
    public static float Log(float value) => MathF.Log(value);
}

// The JIT resolves both references in RollingBoulderPower before entering
// the method. TestMode calls DoDamage directly and never requests a signal.
// Fail loudly if that changes, since a fake signal could affect timing.
public partial class GodotObject
{
    public Error Connect(StringName signal, Callable callable, uint flags) =>
        throw new NotSupportedException("Headless signal");
    public Variant CallDeferred(StringName method, Variant[] args) =>
        throw new NotSupportedException("Headless deferred call");
}
