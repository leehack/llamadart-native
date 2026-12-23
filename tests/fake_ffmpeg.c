// Test double for ffmpeg and ffprobe. Which one it is comes from argv[0];
// what it does comes from FAKE_FFMPEG_MODE. No shell, no child processes.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#define getpid _getpid
#else
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#endif

static void delay(unsigned seconds) {
#ifdef _WIN32
  Sleep(seconds * 1000);
#else
  sleep(seconds);
#endif
}

static void stall(void) {
#ifndef _WIN32
  signal(SIGTERM, SIG_IGN);
#endif
  delay(40);
}

static void log_argv(int argc, char **argv) {
  const char *path = getenv("FAKE_FFMPEG_ARGV_LOG");
  if (!path)
    return;
  FILE *f = fopen(path, "a");
  if (!f)
    return;
  for (int i = 0; i < argc; i++)
    fprintf(f, "%s\n",
            i == 0 ? (strstr(argv[0], "ffprobe") ? "ffprobe" : "ffmpeg")
                   : argv[i]);
  fprintf(f, "--\n");
  fclose(f);
}

static void write_pid(int pid) {
  const char *path = getenv("FAKE_FFMPEG_PIDFILE");
  if (!path)
    return;
  FILE *f = fopen(path, "w");
  if (!f)
    return;
  fprintf(f, "%d\n", pid);
  fclose(f);
}

int main(int argc, char **argv) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  const char *mode = getenv("FAKE_FFMPEG_MODE");
  if (!mode)
    mode = "eof";
  const int is_probe = strstr(argv[0], "ffprobe") != NULL;
  log_argv(argc, argv);
  if (is_probe) {
    if (strcmp(mode, "probe-invalid") == 0)
      return 1;
    if (strcmp(mode, "webp-wide") == 0 ||
        strcmp(mode, "webp-huge") == 0 ||
        strcmp(mode, "webp-aspect") == 0) {
      if (strcmp(mode, "webp-wide") == 0)
        puts("width=16385\nheight=1");
      else if (strcmp(mode, "webp-huge") == 0)
        puts("width=1000000\nheight=1000000");
      else
        puts("width=16384\nheight=1\nsample_aspect_ratio=2:1");
      puts("version=7.1\nr_frame_rate=1/1");
      return 0;
    }
    if (strcmp(mode, "webp-slow") == 0)
      delay(6);
    if (strcmp(mode, "probe-stall") == 0) {
      write_pid((int)getpid());
      stall();
      return 0;
    }
    if (strcmp(mode, "probe-flood") == 0) {
      for (int i = 0; i < 8192; ++i)
        puts("ignored=0000");
    }
    if (strcmp(mode, "frame-estimate") == 0) {
      puts("version=7.1\nwidth=4\nheight=4\nr_frame_rate=4/1\n"
           "duration=1000000000\nnb_frames=8");
      return 0;
    }
    if (strcmp(mode, "probe-crlf") == 0) {
      fputs("version=7.1\r\nwidth=4\r\nheight=4\r\nr_frame_rate=4/1\r\n"
            "start_time=N/A\r\nduration=N/A\r\nnb_frames=N/A\r\n",
            stdout);
      return 0;
    }
    if (strcmp(mode, "locale") == 0) {
      puts("version=7.1\nwidth=4\nheight=4\nr_frame_rate=4.125\n"
           "start_time=0.125\nduration=2.375\nnb_frames=8");
      return 0;
    }
    printf("version=7.1\nwidth=4\nheight=4\nsample_aspect_ratio=1:1\n"
           "r_frame_rate=4/"
           "1\nstart_time=0.000000\nduration=2.000000\nnb_frames=8\n");
    return 0;
  }
#ifdef _WIN32
  if (strcmp(mode, "buffer-staging") == 0) {
    const char *input = NULL;
    for (int i = 1; i < argc; ++i) {
      if (strcmp(argv[i - 1], "-i") == 0)
        input = argv[i];
    }
    if (!input)
      return 2;
    if (strcmp(input, "cache:pipe:0") == 0) {
      FILE *cache = fopen("/tmp/ffcache-fake", "wb");
      if (!cache)
        cache = fopen("./ffcache-fake", "wb");
      if (!cache)
        return 2;
      char bytes[4096];
      size_t size;
      while ((size = fread(bytes, 1, sizeof(bytes), stdin)) != 0) {
        fwrite(bytes, 1, size, cache);
      }
      fclose(cache);
    } else {
      if (strcmp(input, "file:input") != 0)
        return 2;
      FILE *media = fopen("input", "rb");
      if (!media)
        return 2;
      const int first = fgetc(media);
      fclose(media);
      if (first != 'Y')
        return 2;
    }
    write_pid((int)getpid());
    stall();
    return 0;
  }
#else
  if (strcmp(mode, "closed-stdin") == 0) {
    close(STDIN_FILENO);
    write_pid((int)getpid());
    putchar('Y');
    return 0;
  }
  if (strcmp(mode, "check-fd") == 0) {
    const char *text = getenv("FAKE_FFMPEG_SENTINEL_FD");
    if (!text)
      return 2;
    putchar(fcntl(atoi(text), F_GETFD) == -1 && errno == EBADF ? 'Y' : 'N');
    return 0;
  }
  if (strcmp(mode, "orphan") == 0) {
    const pid_t child = fork();
    if (child < 0)
      return 2;
    if (child == 0)
      stall();
    else
      write_pid((int)child);
    return 0;
  }
#endif
  write_pid((int)getpid());
  if (strcmp(mode, "frame-stall") == 0) {
    stall();
    return 0;
  }
  if (strcmp(mode, "webp-slow") == 0)
    delay(6);
  for (int i = 0; i + 1 < argc; ++i) {
    if (strcmp(argv[i], "-f") == 0 && strcmp(argv[i + 1], "f32le") == 0) {
      if (strcmp(mode, "audio-stall") == 0) {
        stall();
        return 0;
      }
      const float pcm[] = {0.25f, -0.5f, 0.75f, -1.f};
      fwrite(pcm, sizeof(pcm[0]), 4, stdout);
      return 0;
    }
  }
  const char *frames_env = getenv("FAKE_FFMPEG_FRAMES");
  const int frames = frames_env ? atoi(frames_env) : 1;
  if (strcmp(mode, "stderr-flood") == 0) {
    // What a damaged file does to a real ffmpeg at -loglevel error.
    setvbuf(stderr, NULL, _IOFBF, 4096);
    char line[128];
    memset(line, 'e', sizeof(line));
    line[sizeof(line) - 1] = '\n';
    for (int i = 0; i < 4096; i++)
      fwrite(line, 1, sizeof(line), stderr);
    fflush(stderr);
  }
  unsigned char frame[48];
  for (int i = 0; i < frames; i++) {
    memset(frame, i + 1, sizeof(frame));
    fwrite(frame, 1, sizeof(frame), stdout);
  }
  fflush(stdout);
  if (strcmp(mode, "partial") == 0) {
    fwrite(frame, 1, 10, stdout);
    fflush(stdout);
    return 0;
  }
  if (strcmp(mode, "stall") == 0) {
    stall();
  }
  return 0;
}
