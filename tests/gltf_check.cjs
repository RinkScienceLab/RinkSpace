/* Run the Khronos validator locally. No upload or remote resources. */
const path = require('node:path');
const fs = require('node:fs');
const validator = require(require.resolve('gltf-validator',{paths:[path.resolve('work/glcheck'),process.cwd()]}));
const file = process.argv[2] || 'results/motion.glb';
const out = process.argv[3] || 'work/gltf_validation.json';
(async () => {
  const report = await validator.validateBytes(new Uint8Array(fs.readFileSync(file)),{
    uri:'motion.glb',maxIssues:40,writeTimestamp:false,
    externalResourceFunction: async () => { throw new Error('Unexpected external resource'); }
  });
  fs.writeFileSync(out,JSON.stringify(report,null,2),'utf8');
  const q=report.issues;
  console.log('glTF validator',report.validatorVersion,q.numErrors,'errors,',q.numWarnings,'warnings,',q.numInfos,'info');
  if(q.messages.length)console.log(q.messages.slice(0,3));
  if(q.numErrors||q.numWarnings)process.exitCode=1;
})().catch(e=>{console.error(e);process.exitCode=1;});
