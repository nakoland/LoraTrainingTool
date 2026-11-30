using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
using System.Text.RegularExpressions;
using System.Windows.Forms;

[assembly: AssemblyTitle("MOSS LoRA 학습")]
[assembly: AssemblyProduct("MOSS LoRA 학습")]

namespace MossApp
{
    internal static class Launcher
    {
        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                string folder = AppDomain.CurrentDomain.BaseDirectory;
                string venv = Path.GetFullPath(Path.Combine(folder, "..", "venv"));
                string python = Path.Combine(venv, "Scripts", "pythonw.exe");
                string config = Path.Combine(venv, "pyvenv.cfg");
                if (File.Exists(config))
                {
                    string home = File.ReadLines(config)
                        .Select(line => Regex.Match(line, @"^\s*home\s*=\s*(.+?)\s*$"))
                        .Where(match => match.Success)
                        .Select(match => match.Groups[1].Value)
                        .FirstOrDefault();
                    if (home != null)
                    {
                        string basePython = Path.Combine(home, "pythonw.exe");
                        if (File.Exists(basePython))
                            python = basePython;
                    }
                }

                string[] arguments = new[] { "-X", "utf8", Path.Combine(folder, "moss_app.py") };
                using (Process.Start(new ProcessStartInfo
                {
                    FileName = python,
                    Arguments = string.Join(" ", arguments.Concat(args).Select(Quote)),
                    WorkingDirectory = folder,
                    UseShellExecute = false,
                    CreateNoWindow = true
                })) { }
                return 0;
            }
            catch (Exception error)
            {
                MessageBox.Show(error.Message, "MOSS LoRA 학습", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
        }

        internal static string Quote(string argument)
        {
            string escaped = Regex.Replace(argument, "(\\\\*)\"", "$1$1\\\"");
            return "\"" + Regex.Replace(escaped, @"\\+$", "$0$0") + "\"";
        }
    }

    public static class ShellIntegration
    {
        private static readonly Guid AppModelFormat = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3");
        private static readonly Guid StoreId = typeof(IPropertyStore).GUID;

        [DllImport("shell32.dll", ExactSpelling = true, PreserveSig = false)]
        [return: MarshalAs(UnmanagedType.Interface)]
        private static extern IPropertyStore SHGetPropertyStoreForWindow(IntPtr window, ref Guid interfaceId);

        public static void ConfigureWindow(IntPtr window, string launcher, string name, string appId)
        {
            Guid interfaceId = StoreId;
            IPropertyStore store = SHGetPropertyStoreForWindow(window, ref interfaceId);
            try
            {
                SetProperty(store, 2, Launcher.Quote(launcher)); // RelaunchCommand
                SetProperty(store, 3, launcher + ",0");         // RelaunchIconResource
                SetProperty(store, 4, name);                   // RelaunchDisplayNameResource
                SetProperty(store, 5, appId);                  // AppUserModelID
            }
            finally
            {
                Marshal.ReleaseComObject(store);
            }
        }

        public static void ClearWindow(IntPtr window)
        {
            Guid interfaceId = StoreId;
            IPropertyStore store = SHGetPropertyStoreForWindow(window, ref interfaceId);
            try
            {
                for (uint id = 5; id >= 2; id--)
                    SetProperty(store, id, null);
            }
            finally
            {
                Marshal.ReleaseComObject(store);
            }
        }

        public static void CreateShortcut(string shortcut, string launcher, string description, string appId)
        {
            var link = (IShellLinkW)new ShellLink();
            try
            {
                link.SetPath(launcher);
                link.SetWorkingDirectory(Path.GetDirectoryName(launcher));
                link.SetIconLocation(launcher, 0);
                link.SetDescription(description);
                var store = (IPropertyStore)link;
                SetProperty(store, 5, appId);
                store.Commit();
                ((IPersistFile)link).Save(shortcut, true);
            }
            finally
            {
                Marshal.ReleaseComObject(link);
            }
        }

        private static void SetProperty(IPropertyStore store, uint id, string text)
        {
            var key = new PropertyKey { Format = AppModelFormat, Id = id };
            var value = new PropVariant();
            if (text != null)
            {
                value.Type = 31; // VT_LPWSTR
                value.Data = Marshal.StringToCoTaskMemUni(text);
            }
            try
            {
                store.SetValue(ref key, ref value);
            }
            finally
            {
                Marshal.FreeCoTaskMem(value.Data);
            }
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct PropertyKey
        {
            public Guid Format;
            public uint Id;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct PropVariant
        {
            public ushort Type;
            private ushort reserved1, reserved2, reserved3;
            public IntPtr Data;
            private IntPtr unionPadding;
        }

        [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IPropertyStore
        {
            void GetCount(out uint count);
            void GetAt(uint index, out PropertyKey key);
            void GetValue(ref PropertyKey key, out PropVariant value);
            void SetValue(ref PropertyKey key, ref PropVariant value);
            void Commit();
        }

        [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
        private class ShellLink { }

        [ComImport, Guid("000214F9-0000-0000-C000-000000000046")]
        [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        private interface IShellLinkW
        {
            void GetPath(); // Unused methods retain their COM vtable slots.
            void GetIDList();
            void SetIDList();
            void GetDescription();
            void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string description);
            void GetWorkingDirectory();
            void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string directory);
            void GetArguments();
            void SetArguments();
            void GetHotkey();
            void SetHotkey();
            void GetShowCmd();
            void SetShowCmd();
            void GetIconLocation();
            void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
            void SetRelativePath();
            void Resolve();
            void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
        }
    }
}
