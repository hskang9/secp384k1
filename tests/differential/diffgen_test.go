// Differential-test generator for the Rust crate.
//
// This file is copied into a checkout of github.com/roasbeef/secp384k1 by
// scripts/differential.sh. It draws random and edge-case inputs, runs them
// through the Go implementation and writes one line per case: the inputs
// followed by Go's outputs. The Rust test `differential_vs_go` replays each
// line and requires identical bytes.

package secp384k1

import (
	"bufio"
	"encoding/hex"
	"fmt"
	"math/big"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"
)

func TestDiffGen(t *testing.T) {
	out := os.Getenv("DIFF_OUT")
	if out == "" {
		t.Skip("DIFF_OUT not set")
	}
	n, _ := strconv.Atoi(os.Getenv("DIFF_N"))
	if n == 0 {
		n = 10000
	}
	seed, _ := strconv.ParseUint(os.Getenv("DIFF_SEED"), 10, 64)

	f, err := os.Create(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	w := bufio.NewWriter(f)
	defer w.Flush()

	g := &gen{r: rand.New(rand.NewPCG(seed, 0x5ec3_84b1))}
	for i := 0; i < n; i++ {
		g.field(w)
		g.scalar(w)
		g.base(w)
		g.mults(w)
		g.lift(w)
		g.key(w)
		g.sign(w)
	}
}

type gen struct{ r *rand.Rand }

var (
	diffP    = new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), 384), big.NewInt(225114369))
	diffN, _ = new(big.Int).SetString("fffffffffffffffffffffffffffffffffffffffffffffffe267ad6b9071c17330362ea374cbd1d5136432c91592e0c71", 16)
)

func hx(b []byte) string { return hex.EncodeToString(b) }

// hm encodes a message with an "m" prefix so an empty one is still a field.
func hm(b []byte) string { return "m" + hex.EncodeToString(b) }

func fromBig(v *big.Int) (b [48]byte) {
	v = new(big.Int).Mod(v, new(big.Int).Lsh(big.NewInt(1), 384))
	v.FillBytes(b[:])
	return
}

// bytes48 returns 48 bytes from a mix of distributions: uniform, small,
// near p, near n, near 2^384, and limbs drawn from carry-heavy patterns.
func (g *gen) bytes48() [48]byte {
	var b [48]byte
	switch g.r.IntN(8) {
	case 0, 1, 2:
		for i := range b {
			b[i] = byte(g.r.Uint32())
		}
	case 3:
		return fromBig(big.NewInt(int64(g.r.IntN(5))))
	case 4:
		return fromBig(new(big.Int).Add(diffP, big.NewInt(int64(g.r.IntN(9)-4))))
	case 5:
		return fromBig(new(big.Int).Add(diffN, big.NewInt(int64(g.r.IntN(9)-4))))
	case 6:
		return fromBig(big.NewInt(-int64(g.r.IntN(5)) - 1))
	default:
		pats := []uint64{0, 1, ^uint64(0), 1 << 63, (1 << 63) - 1, 0xffffffff, 0xffffffff00000000}
		for i := 0; i < 6; i++ {
			v := pats[g.r.IntN(len(pats))]
			for j := 0; j < 8; j++ {
				b[i*8+j] = byte(v >> (56 - 8*j))
			}
		}
	}
	return b
}

func (g *gen) msg() []byte {
	m := make([]byte, g.r.IntN(80))
	for i := range m {
		m[i] = byte(g.r.Uint32())
	}
	return m
}

// FIELD a b ok_a ok_b a+b a-b a*b a^2 -a 1/a sqrt(a)|-
func (g *gen) field(w *bufio.Writer) {
	ab, bb := g.bytes48(), g.bytes48()
	var a, b, r FieldVal
	_, oka := a.SetBytes(&ab)
	_, okb := b.SetBytes(&bb)
	enc := func(f *FieldVal) string { x := f.Bytes(); return hx(x[:]) }
	sum := enc(r.Add(&a, &b))
	diff := enc(r.Sub(&a, &b))
	prod := enc(r.Mul(&a, &b))
	sq := enc(r.Square(&a))
	neg := enc(r.Negate(&a))
	inv := enc(r.Inverse(&a))
	rt := "-"
	if _, ok := r.Sqrt(&a); ok {
		rt = enc(&r)
	}
	fmt.Fprintf(w, "FIELD %s %s %v %v %s %s %s %s %s %s %s\n",
		hx(ab[:]), hx(bb[:]), oka, okb, sum, diff, prod, sq, neg, inv, rt)
}

// SCALAR a b ok_a ok_b a+b a-b a*b a^2 -a 1/a high(a)
func (g *gen) scalar(w *bufio.Writer) {
	ab, bb := g.bytes48(), g.bytes48()
	var a, b, r Scalar
	_, oka := a.SetBytes(&ab)
	_, okb := b.SetBytes(&bb)
	enc := func(s *Scalar) string { x := s.Bytes(); return hx(x[:]) }
	fmt.Fprintf(w, "SCALAR %s %s %v %v %s %s %s %s %s %s %v\n",
		hx(ab[:]), hx(bb[:]), oka, okb,
		enc(r.Add(&a, &b)), enc(r.Sub(&a, &b)), enc(r.Mul(&a, &b)),
		enc(r.Square(&a)), enc(r.Negate(&a)), enc(r.Inverse(&a)), a.IsHigh())
}

func pointStr(p JacobianPoint) string {
	a := p.Affine()
	if a.Infinity {
		return "INF INF"
	}
	x, y := a.X.Bytes(), a.Y.Bytes()
	return hx(x[:]) + " " + hx(y[:])
}

// BASE k(reduced) vartime(k*G) ct(k*G)
func (g *gen) base(w *bufio.Writer) {
	kb := g.bytes48()
	var k Scalar
	k.SetBytes(&kb)
	ct := "INF INF"
	if p, ok := scalarBaseMultCT(&k); ok {
		x, y := p.X.Bytes(), p.Y.Bytes()
		ct = hx(x[:]) + " " + hx(y[:])
	}
	fmt.Fprintf(w, "BASE %s %s %s\n", hx(kb[:]), pointStr(ScalarBaseMult(&k)), ct)
}

// MULTS m k a b: P = m*G; then k*P, a*P + b*G, a*P alone, b*G alone and the
// GLV split of k. One case in eight sets b = -a*m so the sum is infinity.
func (g *gen) mults(w *bufio.Writer) {
	mb, kb, ab, bb := g.bytes48(), g.bytes48(), g.bytes48(), g.bytes48()
	var m, k, a, b Scalar
	m.SetBytes(&mb)
	k.SetBytes(&kb)
	a.SetBytes(&ab)
	b.SetBytes(&bb)
	if g.r.IntN(8) == 0 {
		b.Mul(&a, &m).Negate(&b)
		bb = b.Bytes()
	}
	pj := ScalarBaseMult(&m)
	p := pj.Affine()
	k1, k2, n1, n2 := splitLambda(&k)
	k1b, k2b := k1.Bytes(), k2.Bytes()
	fmt.Fprintf(w, "MULTS %s %s %s %s %s %s %s %s %s %v %s %v\n",
		hx(mb[:]), hx(kb[:]), hx(ab[:]), hx(bb[:]),
		pointStr(ScalarMult(&k, &p)),
		pointStr(DoubleScalarMult(&a, &p, &b)),
		pointStr(DoubleScalarMult(&a, &p, nil)),
		pointStr(DoubleScalarMult(nil, &p, &b)),
		hx(k1b[:]), n1, hx(k2b[:]), n2)
}

// LIFT x odd y|-   (x is reduced mod p first, as Go's SetBytes does)
func (g *gen) lift(w *bufio.Writer) {
	xb := g.bytes48()
	var x FieldVal
	x.SetBytes(&xb)
	odd := g.r.IntN(2) == 1
	var p AffinePoint
	y := "-"
	if p.LiftX(&x, odd) {
		yb := p.Y.Bytes()
		y = hx(yb[:])
	}
	fmt.Fprintf(w, "LIFT %s %v %s\n", hx(xb[:]), odd, y)
}

// KEY sk pk|-  and  PARSE pkbytes ok
func (g *gen) key(w *bufio.Writer) {
	sk := g.bytes48()
	pk := "-"
	if k, err := NewPrivateKey(&sk); err == nil {
		b := k.PublicKey().Bytes()
		pk = hx(b[:])
	}
	fmt.Fprintf(w, "KEY %s %s\n", hx(sk[:]), pk)

	pb := g.bytes48()
	_, err := ParsePublicKey(&pb)
	fmt.Fprintf(w, "PARSE %s %v\n", hx(pb[:]), err == nil)
}

// SIG sk msg aux|- pk sig, then VERIFY pk msg sig ok for the genuine
// signature and for several corruptions of it.
func (g *gen) sign(w *bufio.Writer) {
	var sk [48]byte
	for i := range sk {
		sk[i] = byte(g.r.Uint32())
	}
	key, err := NewPrivateKey(&sk)
	if err != nil {
		return
	}
	msg := g.msg()
	auxs := "-"
	var aux *[48]byte
	if g.r.IntN(2) == 1 {
		var a [48]byte
		for i := range a {
			a[i] = byte(g.r.Uint32())
		}
		aux = &a
		auxs = hx(a[:])
	}
	sig := key.Sign(msg, aux)
	pkb := key.PublicKey().Bytes()
	fmt.Fprintf(w, "SIG %s %s %s %s %s\n", hx(sk[:]), hm(msg), auxs, hx(pkb[:]), hx(sig[:]))

	verify := func(pkb [48]byte, msg []byte, sig [96]byte) {
		ok := false
		if pk, err := ParsePublicKey(&pkb); err == nil {
			ok = pk.Verify(msg, &sig)
		}
		fmt.Fprintf(w, "VERIFY %s %s %s %v\n", hx(pkb[:]), hm(msg), hx(sig[:]), ok)
	}
	verify(pkb, msg, sig)

	bad := sig
	bit := g.r.IntN(96 * 8)
	bad[bit/8] ^= 1 << (bit % 8)
	verify(pkb, msg, bad)

	// Non-canonical r (at least p) and s (at least n) must be rejected
	// before any arithmetic.
	bad = sig
	r := fromBig(new(big.Int).Add(diffP, big.NewInt(int64(g.r.IntN(1000)))))
	copy(bad[:48], r[:])
	verify(pkb, msg, bad)

	bad = sig
	s := fromBig(new(big.Int).Add(diffN, big.NewInt(int64(g.r.IntN(1000)))))
	copy(bad[48:], s[:])
	verify(pkb, msg, bad)

	other := pkb
	other[47] ^= 1
	verify(other, msg, sig)

	verify(pkb, append(append([]byte{}, msg...), 0), sig)

	var junk [96]byte
	copy(junk[:48], sig[:48])
	jb := g.bytes48()
	copy(junk[48:], jb[:])
	verify(pkb, msg, junk)
}
