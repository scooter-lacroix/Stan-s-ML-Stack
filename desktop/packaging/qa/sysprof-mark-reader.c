/* Offline, allow-listed Sysprof marks for the disposable native QA run. */
#include <sysprof-capture.h>

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int listed(const char *value, const char *const *entries)
{
    for (; *entries; entries++)
        if (strcmp(value, *entries) == 0)
            return 1;
    return 0;
}

static int timestamp(const char *str, int64_t *out)
{
    char *end;
    errno = 0;
    const intmax_t value = strtoimax(str, &end, 10);
    if (errno || end == str || *end != 0 || value < 0 || value > INT64_MAX)
        return 0;
    *out = (int64_t)value;
    return 1;
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--clock") == 0) {
        sysprof_clock_init();
        printf("%" PRId64 "\n", (int64_t)SYSPROF_CAPTURE_CURRENT_TIME);
        return 0;
    }
    int64_t start, stop, web_pid;
    if (argc != 5 || !timestamp(argv[2], &start) ||
        !timestamp(argv[3], &stop) || start >= stop ||
        !timestamp(argv[4], &web_pid) || web_pid <= 0 || web_pid > INT32_MAX)
        return 2;

    /* Constant phase labels from the vendor engine, never the mark message. */
    static const char *const phases[] = {
        "ParseHTML", "StyleRecalc", "RenderTreeBuild", "PerformLayout", "RenderTreeLayout",
        "PaintLayer", "DisplayListRecord", "DisplayListReplay", "RenderingUpdate",
        "CompositingUpdate", "RenderingUpdateRunLoopObserver", "LayerTreeHostRenderingUpdate",
        "WaitForCompositionCompletion", "RenderLayerTree", "UpdateLayerContentBuffers",
        NULL
    };
    SysprofCaptureReader *reader = sysprof_capture_reader_new(argv[1]);
    if (!reader)
        return 3;

    SysprofCaptureFrameType type;
    int result = 0;
    unsigned count = 0;
    while (sysprof_capture_reader_peek_type(reader, &type)) {
        if (type != SYSPROF_CAPTURE_FRAME_MARK) {
            if (sysprof_capture_reader_skip(reader))
                continue;
            result = 4;
            break;
        }
        const SysprofCaptureMark *mark = sysprof_capture_reader_read_mark(reader);
        if (!mark) {
            result = 4;
            break;
        }
        if (!memchr(mark->group, 0, sizeof mark->group) ||
            !memchr(mark->name, 0, sizeof mark->name) ||
            mark->frame.pid != web_pid || strcmp(mark->group, "WebKit (Web)") != 0 ||
            !listed(mark->name, phases) ||
            mark->frame.time < start || mark->frame.time >= stop ||
            mark->duration < 0 || mark->duration > stop - mark->frame.time)
            continue;
        if (++count > 10000) {
            result = 4;
            break;
        }
        if (printf("%s\t%s\t%" PRId64 "\n", mark->group, mark->name, mark->duration) < 0) {
            result = 4;
            break;
        }
    }
    sysprof_capture_reader_unref(reader);
    return result;
}
