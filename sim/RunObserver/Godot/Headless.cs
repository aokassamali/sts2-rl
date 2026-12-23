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

public partial struct Vector2I
{
    public static Vector2I One => new(1, 1);
}

public partial class CanvasItem
{
    public void SetVisible(bool visible) => Visible = visible;
    public void SetSelfModulate(Color value) => SelfModulate = value;
}

public partial class Node
{
    public Node? GetNodeOrNull(NodePath path) => GetNodeOrNull<Node>(path);

    // Resolved by the JIT in ReattachPower.DoFadeOutOnAllSegments. There
    // are no creature nodes in headless mode, so it must never need an index.
    public int GetIndex(bool includeInternal) => throw new NotSupportedException("Headless node order");
}
