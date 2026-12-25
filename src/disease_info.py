"""Informasi penyakit daun kopi untuk aplikasi web KopiScan."""

DISEASE_INFO = {
    "Healthy": {
        "display_name": "Sehat (Healthy)",
        "scientific_name": "Coffea sp. — Kondisi Normal",
        "severity": "Aman",
        "badge_color": "#2D6A4F",
        "summary": (
            "Daun kopi tampak hijau merata, permukaan licin/utuh, dan tidak "
            "menunjukkan bercak klorosis, nekrosis, atau jalur gerekan hama."
        ),
        "symptoms": [
            "Warna daun hijau segar merata tanpa bercak kuning atau cokelat.",
            "Tepi daun utuh dan tidak menggulung atau mengering.",
            "Tidak ditemukan serbuk spora oranye atau liang putih pada helai daun.",
        ],
        "recommendations": [
            "Pertahankan pemupukan berimbang dan kelembapan tanah yang stabil.",
            "Lakukan pemangkasan rutin untuk menjaga sirkulasi udara antar tajuk.",
            "Pantau kebun secara berkala (1–2 minggu sekali) untuk deteksi dini.",
        ],
    },
    "Leaf_Rust": {
        "display_name": "Karat Daun (Leaf Rust)",
        "scientific_name": "Hemileia vastatrix",
        "severity": "Tinggi",
        "badge_color": "#D97706",
        "summary": (
            "Penyakit jamur utama pada tanaman kopi yang menyebabkan bercak kuning "
            "dengan serbuk spora berwarna oranye di bagian bawah daun sehingga "
            "menurunkan fotosintesis dan hasil panen."
        ),
        "symptoms": [
            "Bercak kuning pucat di permukaan atas daun.",
            "Serbuk spora berwarna jingga/oranye seperti karat di bagian bawah daun.",
            "Daun cepat menguning lalu rontok pada serangan berat.",
        ],
        "recommendations": [
            "Pangkas dan musnahkan daun yang terinfeksi berat untuk menekan sumber spora.",
            "Atur naungan dan jarak tanam agar tajuk tidak terlalu lembap.",
            "Gunakan fungisida berbahan aktif tembaga atau triazol sesuai dosis anjuran.",
            "Pertimbangkan kultivar kopi tahan karat daun untuk peremajaan.",
        ],
    },
    "Miner": {
        "display_name": "Penggorok Daun (Miner)",
        "scientific_name": "Leucoptera coffeella",
        "severity": "Sedang",
        "badge_color": "#B45309",
        "summary": (
            "Serangan larva ngengat kecil yang menggerek jaringan di antara lapisan "
            "atas dan bawah daun, meninggalkan bercak nekrotik berwarna cokelat "
            "atau abu-abu keperakan."
        ),
        "symptoms": [
            "Bercak cokelat tidak beraturan atau jalur berkelok di permukaan daun.",
            "Area luka tampak kering, tipis, dan kadang seperti melepuh.",
            "Pada populasi tinggi, banyak daun gugur dini.",
        ],
        "recommendations": [
            "Jaga keberadaan musuh alami (tawon parasitoid dan predator serangga).",
            "Bersihkan gulma inang dan daun kering yang jatuh di sekitar pangkal pohon.",
            "Gunakan perangkap feromon untuk memantau populasi ngengat dewasa.",
            "Lakukan pengendalian insektisida selektif hanya jika melewati ambang ekonomi.",
        ],
    },
    "Phoma": {
        "display_name": "Bercak Phoma (Phoma)",
        "scientific_name": "Phoma costarricensis / Boeremia sp.",
        "severity": "Tinggi",
        "badge_color": "#9A3412",
        "summary": (
            "Infeksi jamur yang sering menyerang tunas muda, tepi daun, dan buah "
            "muda terutama pada suhu sejuk dan kelembapan tinggi, menyebabkan jaringan "
            "menghitam dan mengering."
        ),
        "symptoms": [
            "Bercak hitam atau cokelat tua yang melebar dari tepi/ujung daun.",
            "Daun muda dapat melengkung, berlubang, atau mengering.",
            "Dapat menyebar ke ranting muda (mati pucuk) saat curah hujan tinggi.",
        ],
        "recommendations": [
            "Kurangi kelembapan kebun dengan drainase baik dan pemangkasan tajuk.",
            "Hindari pemupukan nitrogen berlebih yang membuat tunas terlalu lunak.",
            "Pasang penahan angin di area dataran tinggi yang berangin kencang.",
            "Aplikasikan fungisida preventif sesuai rekomendasi penyuluh pertanian.",
        ],
    },
    "Cerscospora": {
        "display_name": "Bercak Daun Cercospora (Cerscospora)",
        "scientific_name": "Cercospora coffeicola",
        "severity": "Sedang",
        "badge_color": "#DC2626",
        "summary": (
            "Penyakit jamur yang menimbulkan bercak bulat seperti mata katak "
            "(frog-eye leaf spot) dengan pusat abu-abu pucat dan tepi cokelat kemerahan. "
            "Sering diperparah oleh kekurangan nutrisi dan paparan sinar matahari penuh."
        ),
        "symptoms": [
            "Bercak bulat kecil dengan tepi cokelat kemerahan dan tengah abu-abu pucat.",
            "Sering muncul lingkaran kuning (halo klorosis) di sekeliling bercak.",
            "Daun dapat menguning dan gugur lebih awal jika nutrisi tanaman kurang.",
        ],
        "recommendations": [
            "Perbaiki nutrisi tanaman terutama unsur N, K, dan bahan organik.",
            "Tambahkan pohon penaung ringan untuk mengurangi stres cahaya berlebih.",
            "Sanitasi daun terserang berat dan jaga kebersihan area pembibitan.",
            "Gunakan fungisida sesuai petunjuk jika intensitas serangan terus meningkat.",
        ],
    },
}

CLASS_ORDER = ["Cerscospora", "Healthy", "Leaf_Rust", "Miner", "Phoma"]


def format_class_label(class_name: str) -> str:
    """Mengembalikan nama tampilan kelas yang ramah pengguna."""
    info = DISEASE_INFO.get(class_name)
    return info["display_name"] if info else class_name.replace("_", " ")
