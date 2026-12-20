package net.sourceforge.opencamera;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import android.content.Context;
import android.system.Os;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;

/**
 * On-device verification that {@link StorageUtils#isOutputPathSafe(String, String)} resolves
 * POSIX symlinks on Android's runtime and refuses paths that traverse a symlink into the
 * application's private data directory.
 */
@RunWith(AndroidJUnit4.class)
public class StorageUtilsSymlinkInstrumentedTest {
    private static final String SENTINEL = "ORIGINAL-PREFS-BYTES";

    private File sandboxRoot;

    @Before
    public void setUp() {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        sandboxRoot = new File(context.getCacheDir(), "storage_utils_symlink_test");
        deleteRecursively(sandboxRoot);
        assertTrue(sandboxRoot.mkdirs());
    }

    @After
    public void tearDown() {
        if (sandboxRoot != null) {
            deleteRecursively(sandboxRoot);
        }
    }

    @Test
    public void refusesSymlinkIntoSimulatedDataDir() throws Exception {
        File fakeDataDir = new File(sandboxRoot, "data/io.github.ysdede.opencameraomt");
        File sharedPrefsDir = new File(fakeDataDir, "shared_prefs");
        assertTrue(sharedPrefsDir.mkdirs());

        File victim = new File(sharedPrefsDir, "prefs.xml");
        writeUtf8(victim, SENTINEL);

        File link = new File(sandboxRoot, "public_link");
        Os.symlink(fakeDataDir.getAbsolutePath(), link.getAbsolutePath());

        String attackPath = new File(link, "shared_prefs/prefs.xml").getAbsolutePath();
        boolean safe = StorageUtils.isOutputPathSafe(attackPath, fakeDataDir.getAbsolutePath());
        if (safe) {
            writeUtf8(new File(attackPath), "OVERWRITTEN");
        }

        assertFalse("Android File.getCanonicalPath() must refuse symlink into dataDir: " + attackPath, safe);
        assertEquals(SENTINEL, readUtf8(victim));
    }

    @Test
    public void refusesSymlinkIntoRealAppDataDir() throws Exception {
        Context context = InstrumentationRegistry.getInstrumentation().getTargetContext();
        String realDataDir = context.getApplicationInfo().dataDir;

        // Symlink inside cacheDir pointing to the real application dataDir. Even for a
        // non-existent target file under shared_prefs/, canonicalization must resolve the
        // symlinked parent and refuse the write.
        File link = new File(sandboxRoot, "link_to_real_data");
        Os.symlink(realDataDir, link.getAbsolutePath());

        String attackPath = new File(link, "shared_prefs/nonexistent_extra_output.xml").getAbsolutePath();
        assertFalse("guard must refuse symlink targeting real app dataDir: " + attackPath,
                StorageUtils.isOutputPathSafe(attackPath, realDataDir));
    }

    private static void writeUtf8(File file, String text) throws Exception {
        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
        }
    }

    private static String readUtf8(File file) throws Exception {
        byte[] buf = new byte[(int) file.length()];
        try (FileInputStream in = new FileInputStream(file)) {
            int off = 0;
            while (off < buf.length) {
                int n = in.read(buf, off, buf.length - off);
                if (n < 0) break;
                off += n;
            }
        }
        return new String(buf, StandardCharsets.UTF_8);
    }

    private static void deleteRecursively(File f) {
        if (f == null || !f.exists()) return;
        // Avoid following symlinks during cleanup: compare canonical vs absolute parent.
        File[] children = f.listFiles();
        if (children != null) {
            try {
                boolean isSymlink = !f.getCanonicalPath().equals(f.getAbsolutePath())
                        && f.getParentFile() != null
                        && !new File(f.getParentFile().getCanonicalFile(), f.getName())
                                .equals(f.getCanonicalFile());
                if (!isSymlink) {
                    for (File c : children) {
                        deleteRecursively(c);
                    }
                }
            } catch (Exception ignored) {
                // Fall through and unlink f itself.
            }
        }
        //noinspection ResultOfMethodCallIgnored
        f.delete();
    }
}
