import fs from 'node:fs';
// Keep standalone generation and comparisons stable on CRLF checkouts.
const read=p=>fs.readFileSync(new URL('../'+p,import.meta.url),'utf8').replace(/\r\n/g,'\n');
const stripImports=src=>src.replace(/^import[\s\S]*?\sfrom\s+['"][^'"]+['"];\r?\n/gm,'').replace(/^export (const|function) /gm,'$1 ').replace('export {encodePV2State};','');
const index=read('index.html');
const style=read('src/style.css');
const game=stripImports(read('src/game.js'));
const boardLayout=stripImports(read('src/board-layout.js'));
const cpuCatalog=stripImports(read('src/cpu-catalog.js'));
const agent=stripImports(read('src/agent.js'));
const strong=stripImports(read('src/strong-ai.js'));
const neuralWeights=stripImports(read('src/neural-weights.js'));
const neural=stripImports(read('src/neural-ai.js'));
const pv2=stripImports(read('src/pv2-ai.js'));
const direct=stripImports(read('src/direct-policy.js'));
const checkpointData=stripImports(read('src/trained-model-data.js'));
const passCheckpointData=stripImports(read('src/pass-trained-model-data.js'));
const trained=stripImports(read('src/trained-direct-ai.js'));
// Standalone concatenation would redeclare pv2-ai.js's top-level relu/linear.
// Isolate the comparison implementation while exposing only its public API.
const comparison='const {COMPARISON_ARCHS,comparisonShape,validateComparisonModel,evaluateComparison,selectComparisonMove}=(()=>{\n'+
  stripImports(read('src/architecture-comparison.js'))+
  '\nreturn {COMPARISON_ARCHS,comparisonShape,validateComparisonModel,evaluateComparison,selectComparisonMove};\n})();';
const eliteWeights=stripImports(read('src/elite-model-data.js'));
const elite=stripImports(read('src/elite-models.js'));
const squareWeights=stripImports(read('src/square-policy-weights.js'));
const square=stripImports(read('src/square-policy.js'));
const deepWeights=stripImports(read('src/square-deep-model-data.js'));
const squareDeep=stripImports(read('src/square-deep-ai.js'));
const squareBoostWeights=stripImports(read('src/square-boost-model-data.js'));
const squareBoost=stripImports(read('src/square-boost-ai.js'));
// Isolate hybrid helper names from other non-module scripts in play.html.
const squareHybrid='const {SQUARE_HYBRID_VARIANTS,SQUARE_HYBRID_LEVEL,chooseSquareHybridMove,squareHybridModelInfo}=(()=>{\n'+
  stripImports(read('src/square-hybrid-ai.js'))+
  '\nreturn {SQUARE_HYBRID_VARIANTS,SQUARE_HYBRID_LEVEL,chooseSquareHybridMove,squareHybridModelInfo};\n})();';
const cpuEngine=stripImports(read('src/cpu-engine.js'));
const insights=stripImports(read('src/insights.js'));
const online=stripImports(read('src/online.js'));
const matchmaking=stripImports(read('src/matchmaking.js'));
const ui=stripImports(read('src/main.js'));
const cssTag='<link rel="stylesheet" href="./src/style.css" />';
const jsTag='<script type="module" src="./src/main.js"></script>';
if(!index.includes(cssTag)||!index.includes(jsTag)) throw Error('index.html template changed');
const bundled=index.replace(cssTag,'<style>\n'+style+'\n</style>')
 .replace(jsTag,'<script>\n'+game+'\n'+boardLayout+'\n'+cpuCatalog+'\n'+agent+'\n'+strong+'\n'+neuralWeights+'\n'+neural+'\n'+pv2+'\n'+direct+ '\n'+checkpointData+'\n'+passCheckpointData+'\n'+trained+'\n'+comparison+'\n'+eliteWeights+'\n'+elite+'\n'+squareWeights+'\n'+square+'\n'+deepWeights+'\n'+squareDeep+'\n'+squareBoostWeights+'\n'+squareBoost+'\n'+squareHybrid+'\n'+cpuEngine+'\n'+insights+'\n'+online+'\n'+matchmaking+'\n'+ui+'\n</script>')
 .replace('</title>',' · オフライン版</title>')
 .replace('<script src="./match-config.js"></script>','<script>window.THREE_COLOR_MATCH_URL="";</script>');
const output=new URL('../play.html',import.meta.url);
if(process.argv.includes('--check')) {
  if(!fs.existsSync(output)||read('play.html')!==bundled) {
    console.error('play.html is out of date. Run npm run build:standalone');
    process.exitCode=1;
  } else console.log('Offline play.html is up to date');
} else {
  fs.writeFileSync(output,bundled,'utf8');
  console.log('Generated playable single-file: play.html');
}
