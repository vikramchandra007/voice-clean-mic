param([string]$SetTo = "", [int[]]$Roles = @())
# Lists capture endpoints and the default capture device for each role (0 console, 1 multimedia,
# 2 communications). With -SetTo "<name part>" -Roles 0,1 it sets those roles' default.
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

[StructLayout(LayoutKind.Sequential)] public struct PROPERTYKEY { public Guid fmtid; public int pid; }
[StructLayout(LayoutKind.Sequential)] public struct PROPVARIANT { public ushort vt; ushort r1, r2, r3; public IntPtr p; IntPtr p2; }

[ComImport, Guid("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPropertyStore { int GetCount(out int c); int GetAt(int i, out PROPERTYKEY k); int GetValue(ref PROPERTYKEY k, out PROPVARIANT v); }

[ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice { int Activate(ref Guid iid, int ctx, IntPtr p, [MarshalAs(UnmanagedType.IUnknown)] out object o);
  int OpenPropertyStore(int access, out IPropertyStore ps); int GetId([MarshalAs(UnmanagedType.LPWStr)] out string id); int GetState(out int s); }

[ComImport, Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceCollection { int GetCount(out int c); int Item(int i, out IMMDevice d); }

[ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator { int EnumAudioEndpoints(int flow, int mask, out IMMDeviceCollection c);
  int GetDefaultAudioEndpoint(int flow, int role, out IMMDevice d); }

[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator { }

[ComImport, Guid("f8679f50-850a-41cf-9c72-430f290290c8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPolicyConfig { int a(); int b(); int c(); int d(); int e(); int f(); int g(); int h(); int i(); int j();
  int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string id, int role); }

[ComImport, Guid("870af99c-171d-4f9e-af0d-e63df40c2bc9")] class CPolicyConfigClient { }

public static class DefMic {
  static string Name(IMMDevice d) {
    IPropertyStore ps; d.OpenPropertyStore(0, out ps);
    var k = new PROPERTYKEY { fmtid = new Guid("a45c254e-df1c-4efd-8020-67d146a850e0"), pid = 14 };
    PROPVARIANT v; ps.GetValue(ref k, out v);
    return v.p == IntPtr.Zero ? "?" : Marshal.PtrToStringUni(v.p);
  }
  public static string[][] List() {
    var en = (IMMDeviceEnumerator)new MMDeviceEnumerator();
    IMMDeviceCollection col; en.EnumAudioEndpoints(1, 1, out col);
    int n; col.GetCount(out n); var r = new string[n][];
    for (int i = 0; i < n; i++) { IMMDevice d; col.Item(i, out d); string id; d.GetId(out id); r[i] = new[] { Name(d), id }; }
    return r;
  }
  public static string Default(int role) {
    var en = (IMMDeviceEnumerator)new MMDeviceEnumerator();
    IMMDevice d; if (en.GetDefaultAudioEndpoint(1, role, out d) != 0) return "(none)";
    return Name(d);
  }
  public static int Set(string id, int role) { return ((IPolicyConfig)new CPolicyConfigClient()).SetDefaultEndpoint(id, role); }
}
"@

$roleNames = @('console', 'multimedia', 'communications')
if ($SetTo) {
  $dev = [DefMic]::List() | Where-Object { $_[0] -like "*$SetTo*" } | Select-Object -First 1
  if (-not $dev) { throw "no capture device matching $SetTo" }
  foreach ($r in $Roles) { "set $($roleNames[$r]) -> $($dev[0]): hr=$([DefMic]::Set($dev[1], $r))" }
}
"Active capture devices:"; [DefMic]::List() | ForEach-Object { "  $($_[0])" }
foreach ($r in 0..2) { "Default ($($roleNames[$r])): $([DefMic]::Default($r))" }
