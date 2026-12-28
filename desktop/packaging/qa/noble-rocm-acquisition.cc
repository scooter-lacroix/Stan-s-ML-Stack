// Test-only native artifact acquisition on an ordinary, nonroot Noble runner.
// Do not build or link this file into the distro broker or desktop app.
#define RUSTY_BROKER_FIXTURE 1
#include "../linux/rocm-broker/native/locked_plan.cc"
#include <apt-pkg/acquire.h>
#include <apt-pkg/acquire-item.h>
#include <apt-pkg/hashes.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <iterator>
#include <utility>
#include <sys/prctl.h>
#include <thread>

namespace {
constexpr unsigned core = 9;
constexpr uint16_t core_mask = 1u << core;
constexpr auto deadline = std::chrono::seconds(35);
static_assert(std::size(pins) == 11);
static_assert(pins[core].bytes == 29140);
const std::string leaf = std::string(pins[core].name) + "_" + pins[core].version + "_amd64.deb";
struct Fd {
    int fd = -1;
    explicit Fd(int value) : fd(value) {}
    ~Fd() { if (fd >= 0) close(fd); }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
};
bool same(const struct stat &a, const struct stat &b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_uid == b.st_uid &&
        a.st_gid == b.st_gid && a.st_mode == b.st_mode && a.st_nlink == b.st_nlink &&
        a.st_size == b.st_size && a.st_mtim.tv_sec == b.st_mtim.tv_sec &&
        a.st_mtim.tv_nsec == b.st_mtim.tv_nsec && a.st_ctim.tv_sec == b.st_ctim.tv_sec &&
        a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}
bool own_directory(const fs::path &p) {
    struct stat m {};
    return fs::canonical(p) == p && lstat(p.c_str(), &m) == 0 && S_ISDIR(m.st_mode) &&
        m.st_uid == getuid() && (m.st_mode & 0022) == 0;
}
struct HeldFile {
    fs::path path;
    Fd pinned;
    Fd data;
    struct stat identity {};
    bool valid = false;
    static int pin(const fs::path &file) {
        return open(file.c_str(), O_PATH | O_NOFOLLOW | O_CLOEXEC);
    }
    static int reopen(int fd, size_t max) {
        struct stat m {};
        if (fd < 0 || fstat(fd, &m) || !S_ISREG(m.st_mode) || m.st_nlink != 1 ||
            m.st_uid != getuid() || (m.st_mode & 06022) != 0 || m.st_size < 0 ||
            static_cast<unsigned long long>(m.st_size) > max) return -1;
        return open(("/proc/self/fd/" + std::to_string(fd)).c_str(), O_RDONLY | O_CLOEXEC);
    }
    HeldFile(fs::path p, size_t max) : path(std::move(p)), pinned(pin(path)), data(reopen(pinned.fd, max)) {
        struct stat now {};
        valid = data.fd >= 0 && fstat(pinned.fd, &identity) == 0 && fstat(data.fd, &now) == 0 &&
            same(now, identity);
    }
    bool current() const {
        struct stat a {}, b {};
        return valid && lstat(path.c_str(), &a) == 0 && fstat(data.fd, &b) == 0 &&
            same(identity, a) && same(identity, b);
    }
    std::string sha256() const {
        if (!current() || lseek(data.fd, 0, SEEK_SET) != 0) return {};
        Hashes h(Hashes::SHA256SUM);
        if (identity.st_size != 0 && !h.AddFD(data.fd, static_cast<unsigned long long>(identity.st_size))) return {};
        char extra{};
        if (read(data.fd, &extra, 1) != 0 || !current()) return {};
        return h.GetHashString(Hashes::SHA256SUM).HashValue();
    }
    std::string text() const {
        if (!current() || lseek(data.fd, 0, SEEK_SET) != 0) return {};
        std::string s(static_cast<size_t>(identity.st_size), '\0');
        size_t pos = 0;
        while (pos < s.size()) {
            auto n = read(data.fd, s.data() + pos, s.size() - pos);
            if (n <= 0) return {};
            pos += static_cast<size_t>(n);
        }
        char extra{};
        if (read(data.fd, &extra, 1) != 0 || !current()) return {};
        return s;
    }
};
bool hex_digest(const std::string &s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}
std::string trim_newline(std::string s) {
    while (!s.empty() && s.back() == '\n') s.pop_back();
    return s;
}
struct Review {
    std::string record, status, extended;
    std::unique_ptr<HeldFile> status_fd, extended_fd;
    unsigned records = 0;
    bool unchanged() const {
        return status_fd && extended_fd && status_fd->sha256() == status && extended_fd->sha256() == extended;
    }
};
int capture(void *context) {
    auto &r = *static_cast<Review *>(context);
    if (r.status_fd || r.extended_fd) return 0;
    r.status_fd = std::make_unique<HeldFile>("status", 2 * 1024 * 1024);
    r.extended_fd = std::make_unique<HeldFile>("extended_states", 2 * 1024 * 1024);
    return r.unchanged();
}
int record(void *context, unsigned index, const char *data, size_t size) {
    auto &r = *static_cast<Review *>(context);
    if (index != core || !data || size == 0 || size > 256 * 1024 ||
        trim_newline(std::string(data, size)) != r.record || !r.unchanged()) return 0;
    ++r.records;
    return 1;
}
bool locks(const fs::path &root) {
    return kernel_parent_lock(root / "lock-frontend") && kernel_parent_lock(root / "lock") &&
        kernel_parent_lock(root / "cache/archives/lock");
}
void event(const char *name) {
    std::cout << "RUSTY_NOBLE_ACQUISITION " << name << std::endl;
}
bool stop() { return fs::exists("stop"); }
bool witness(const fs::path &root, const char *ready) {
    // A separate, nonprivileged process checks all three locks while this
    // exact PM and, on success, the exact archive FD remain live.
    std::ofstream stream(root / ready);
    stream << "ready";
    stream.close();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!fs::exists(root / "release")) {
        if (std::chrono::steady_clock::now() >= until) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return locks(root);
}
bool exact_item(pkgAcquire::Item *item, const fs::path &archives, bool final) {
    const auto sums = item->GetExpectedHashes();
    const auto *sha = sums.find("SHA256");
    return item->DescURI() == pins[core].uri && item->IsTrusted() && !item->Local &&
        item->FileSize == pins[core].bytes && sums.FileSize() == pins[core].bytes &&
        sha && sha->HashValue() == pins[core].sha && item->DestFile ==
        (final ? archives / leaf : archives / "partial" / leaf).string();
}
struct Progress final : pkgAcquireStatus {
    fs::path archives;
    std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now() + deadline;
    unsigned fetched = 0, done = 0, pulses = 0;
    unsigned long long bytes = 0;
    bool unexpected = false;
    explicit Progress(fs::path root) : archives(std::move(root)) { MorePulses = true; }
    bool MediaChange(std::string, std::string) override { unexpected = true; return false; }
    void IMSHit(pkgAcquire::ItemDesc &) override { unexpected = true; }
    void Fetch(pkgAcquire::ItemDesc &d) override {
        if (d.URI != pins[core].uri || ++fetched != 1) unexpected = true;
    }
    void Done(pkgAcquire::ItemDesc &d) override {
        if (d.URI != pins[core].uri || ++done != 1) unexpected = true;
    }
    void Fail(pkgAcquire::ItemDesc &) override { unexpected = true; }
    void Fetched(unsigned long long size, unsigned long long resume) override {
        if (size != pins[core].bytes || resume != 0 || bytes != 0) unexpected = true;
        bytes += size;
        pkgAcquireStatus::Fetched(size, resume);
    }
    bool Pulse(pkgAcquire *owner) override {
        ++pulses;
        if (!pkgAcquireStatus::Pulse(owner) || unexpected || stop() ||
            std::chrono::steady_clock::now() >= end) return false;
        const auto b = owner->ItemsBegin(), e = owner->ItemsEnd();
        if (b == e || std::next(b) != e || !exact_item(*b, archives, (*b)->Complete)) {
            unexpected = true;
            return false;
        }
        return true;
    }
};
bool method_admitted(const fs::path &root, HeldFile &binary, const std::string &sha) {
    const auto methods = root / "methods";
    struct stat link {};
    return own_directory(methods) && fs::symlink_status(methods / "https").type() == fs::file_type::symlink &&
        lstat((methods / "https").c_str(), &link) == 0 && link.st_uid == getuid() &&
        fs::read_symlink(methods / "https") == "http" && fs::canonical(methods / "https") == methods / "http" &&
        std::distance(fs::directory_iterator(methods), fs::directory_iterator{}) == 2 &&
        binary.current() && (binary.identity.st_mode & 0111) != 0 &&
        hex_digest(sha) && binary.text().compare(0, 4, "\x7f" "ELF") == 0 && binary.sha256() == sha;
}
int run(const std::string &mode) {
    // Standard rootless runner, never a set-id or capability-bearing helper.
    if (getuid() == 0 || geteuid() != getuid() || getgid() != getegid() ||
        prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 || prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) != 1) return 10;
    std::ifstream proc("/proc/self/status");
    std::string line;
    unsigned capability_zero = 0;
    while (std::getline(proc, line)) {
        if (line.compare(0, 7, "CapEff:") != 0 && line.compare(0, 7, "CapPrm:") != 0) continue;
        if (line.substr(7).find_first_not_of(" \t0") != std::string::npos) return 10;
        ++capability_zero;
    }
    if (capability_zero != 2) return 10;
    const auto root = fs::current_path();
    if (!own_directory(root) || !own_directory(root / "cache/archives") ||
        !own_directory(root / "cache/archives/partial") || !init_fixture()) return 11;
    Review review;
    review.record = trim_newline(HeldFile("approved-record", 256 * 1024).text());
    review.status = trim_newline(HeldFile("status.sha256", 65).text());
    review.extended = trim_newline(HeldFile("extended.sha256", 65).text());
    if (review.record.empty() || !hex_digest(review.status) || !hex_digest(review.extended)) return 12;
    auto plan = create(record, capture, &review);
    if (mode == "changed-record") {
        if (plan) return 13;
        event("signedRecordRejected");
        return 0;
    }
    if (!plan || plan->mask != core_mask || review.records != 1 || !review.unchanged() || !locks(root)) return 14;
    event("exactOneBodyPlanLocked");
    if (mode == "stop-before") {
        if (!stop()) return 15;
        event("stoppedBeforeMethods");
        return 0;
    }
    if (stop()) return 16;
    HeldFile method(root / "methods/http", 2 * 1024 * 1024);
    std::string method_sha = trim_newline(HeldFile("method.sha256", 65).text());
    const bool admitted = method_admitted(root, method, method_sha);
    if (mode == "bad-method") {
        if (admitted) return 17;
        event("unverifiedMethodRejected");
        return 0;
    }
    if (!admitted || !review.unchanged() || !locks(root)) return 18;
    // Explicit fixture-only relocation of the authenticated original Noble
    // method; no root, alternate source, system config or policy changes.
    _config->Set("Dir::Bin::Methods", (root / "methods").string());
    _config->Set("Acquire::Retries", "0");
    _config->Set("Acquire::https::AllowRedirect", "false");
    _config->Set("Acquire::http::AllowRedirect", "false");
    _config->Set("Acquire::https::Verify-Peer", "true");
    _config->Set("Acquire::https::Verify-Host", "true");
    _config->Set("Acquire::https::Timeout", "15");
    _config->Set("Acquire::http::Timeout", "15");
    const auto sandbox = _config->Find("APT::Sandbox::User");
    if (sandbox.empty() || sandbox == "root" || stop()) return 19;
    if (!method_admitted(root, method, method_sha)) return 20;
    const auto archives = root / "cache/archives";
    Progress progress(archives);
    pkgAcquire acquire(&progress);
    if (!plan->manager->GetArchives(&acquire, plan->cache->GetSourceList(), plan->records.get()) ||
        _error->PendingError()) return 21;
    const auto item = acquire.ItemsBegin();
    if (item == acquire.ItemsEnd() || std::next(item) != acquire.ItemsEnd() ||
        !exact_item(*item, archives, false) || (*item)->Complete ||
        (*item)->Status != pkgAcquire::Item::StatIdle || (*item)->PartialSize != 0 ||
        (*item)->Retries != 0 || acquire.FetchNeeded() != pins[core].bytes ||
        acquire.TotalNeeded() != pins[core].bytes || !locks(root) || !review.unchanged()) return 22;
    event("oneAuthenticatedNativeQueue");
    if (mode == "stop-queued") {
        // Exercise a real populated native queue but do not begin transfer.
        // The positive case below is the only call to Run.
        if (!witness(root, "queued")) return 23;
        if (!stop()) return 24;
        event("stoppedBeforeTransfer");
        return 0;
    }
    if (mode != "acquire" || stop() || !witness(root, "queued") || stop() ||
        !review.unchanged() || !method_admitted(root, method, method_sha)) return 25;
    fs::remove(root / "release");
    event("transferEntered");
    const auto result = acquire.Run(100000);
    if (result != pkgAcquire::Continue || _error->PendingError() || stop() ||
        progress.unexpected || progress.fetched != 1 || progress.done != 1 ||
        progress.bytes != pins[core].bytes || _config->Find("APT::Sandbox::User") != sandbox) return 26;
    const auto end_item = acquire.ItemsBegin();
    if (end_item == acquire.ItemsEnd() || std::next(end_item) != acquire.ItemsEnd() ||
        !exact_item(*end_item, archives, true) || !(*end_item)->Complete ||
        (*end_item)->Status != pkgAcquire::Item::StatDone) return 27;
    HeldFile body(archives / leaf, pins[core].bytes);
    if (!body.valid || static_cast<unsigned long long>(body.identity.st_size) != pins[core].bytes ||
        body.sha256() != pins[core].sha || !locks(root) || !review.unchanged() ||
        !method_admitted(root, method, method_sha) || !absent_cache_leaf(archives / "partial" / leaf)) return 28;
    // Keep the native PM, opaque locks and this actual O_PATH/regular held FD
    // alive while the independent process tries each kernel lock and hashes
    // the final archive. Rehash the held inode after external verification.
    if (!witness(root, "body-held") || stop() || body.sha256() != pins[core].sha ||
        !review.unchanged() || !locks(root)) return 29;
    event("oneVerifiedBodyHeld");
    return 0;
}
} // namespace
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try { return run(argv[1]); }
    catch (...) { return 3; }
}
