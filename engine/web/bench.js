// Positions searched per second, for each version of the engine. node engine/web/bench.js
const TESTS = ['xxxxxxxx................oooooooo', 'xx.xx.x..x.x.x......o.o.oo.oo.oo', '.x.x..x.x..x....o..x..o..o..oo..', 'x...x.......X.x....o...o..o...O.'];
const VALUE = { x: -1, X: -2, o: 1, O: 2, '.': 0 };

export async function race(load, JsEngine, bytes, simd, say, ms = 1500) {
    const versions = [['JavaScript', () => new JsEngine(bytes.net)], ['WebAssembly', () => load(bytes.plain, bytes.net)]];
    if (simd) versions.push(['WebAssembly + SIMD', () => load(bytes.simd, bytes.net)]);
    for (const [name, make] of versions) {
        const engine = await make();
        engine.search([...TESTS[0]].map(c => VALUE[c]), { ms: 700 }); // let the browser compile it properly first
        let nodes = 0, time = 0;
        const depths = [];
        for (const t of TESTS) {
            engine.reset();
            const start = performance.now(), r = engine.search([...t].map(c => VALUE[c]), { ms });
            time += performance.now() - start; nodes += r.nodes; depths.push(r.depth);
        }
        say({ name, perSecond: Math.round(nodes / time * 1000), depths });
        await new Promise(r => setTimeout(r, 50));
    }
}

if (typeof process !== 'undefined' && process.argv[1]?.endsWith('bench.js')) {
    const { readFileSync } = await import('node:fs');
    const { load, hasSimd } = await import('./engine.js');
    const { JsEngine } = await import('./js-engine.js');
    const at = f => readFileSync(new URL(`./${f}`, import.meta.url));
    await race(load, JsEngine, { net: at('net.bin'), plain: at('engine.wasm'), simd: at('engine-simd.wasm') }, hasSimd(), r => console.log(r));
}
